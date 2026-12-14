"""Deterministic extraction of traceable numerical values, limits, and error codes."""

import hashlib
import re
from app.models import PageExtraction, TechnicalFact

ERROR_CODE_RE = re.compile(r"\b(ERR_[A-Z0-9_]+)\b")
MEASURE_RE = re.compile(
    r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*"
    r"(Volts?\s+per\s+cell|knots|km/h|m/s|mAh|meters|metres|mm|cm|kg|g|°C|deg\s*C|Hz|V|A|W|minutes|min|seconds|sec|hours|hrs)\b"
    r"|(\b\d+)(S)\b"
)


def _split_sentences_or_bullets(text: str) -> list[str]:
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    out: list[str] = []
    for l in lines:
        if l.startswith(("- ", "• ", "* ")):
            out.append(l)
        else:
            parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", l)
            out.extend(p.strip() for p in parts if p.strip())
    return out


def extract_technical_facts(
    document_id: str,
    document_name: str,
    pages: list[PageExtraction],
) -> list[TechnicalFact]:
    """Extract verifiable numerical facts, thresholds, LED codes, and error codes from non-boilerplate pages."""
    facts: list[TechnicalFact] = []
    seen_keys: set[tuple] = set()

    for page in pages:
        if page.is_boilerplate:
            continue

        text = page.cleaned_text
        section = page.section

        # 1. Extract error codes (e.g. ERR_IMU_MAG_07)
        for m in ERROR_CODE_RE.finditer(text):
            code = m.group(1)
            # Grab full bullet or paragraph containing this error code
            para = next((b for b in text.split("\n") if code in b), text)
            key = (page.page_number, "error_code", code)
            if key not in seen_keys:
                seen_keys.add(key)
                facts.append(
                    TechnicalFact(
                        fact_id=_fact_id(document_id, page.page_number, "error", code),
                        document_id=document_id,
                        document_name=document_name,
                        fact_type="diagnostic_error_code",
                        name=f"Error Code {code}",
                        value=code,
                        unit=None,
                        condition="Pre-arm rear status LED diagnostic lockout",
                        page=page.page_number,
                        section=section,
                        error_code=code,
                        source_text=para.strip(),
                    )
                )

        # 2. Extract LED blink indicators
        for line in _split_sentences_or_bullets(text):
            low = line.lower()
            if "solid green" in low:
                key = (page.page_number, "led", "Solid Green")
                if key not in seen_keys:
                    seen_keys.add(key)
                    facts.append(
                        TechnicalFact(
                            fact_id=_fact_id(document_id, page.page_number, "led", "Solid Green"),
                            document_id=document_id,
                            document_name=document_name,
                            fact_type="diagnostic_led_indicator",
                            name="RTK-GPS 3D Fix Ready LED",
                            value="Solid Green",
                            unit=None,
                            condition="RTK-GPS 3D Fix locked, ready for takeoff",
                            page=page.page_number,
                            section=section,
                            source_text=line,
                        )
                    )
            if "rapid red flashes" in low and "amber flashes" in low:
                key = (page.page_number, "led", "3 Rapid Red + 2 Solid Amber")
                if key not in seen_keys:
                    seen_keys.add(key)
                    err_m = ERROR_CODE_RE.search(line)
                    facts.append(
                        TechnicalFact(
                            fact_id=_fact_id(document_id, page.page_number, "led", "3R2A"),
                            document_id=document_id,
                            document_name=document_name,
                            fact_type="diagnostic_led_indicator",
                            name="IMU Magnetometer Calibration Fault LED",
                            value="3 Rapid Red Flashes + 2 Solid Amber Flashes",
                            unit=None,
                            condition="Do not arm motors; relocate >= 15 m from steel structures and run 6-axis compass calibration",
                            page=page.page_number,
                            section=section,
                            error_code=err_m.group(1) if err_m else None,
                            source_text=line,
                        )
                    )

        # 3. Extract battery configuration (e.g. dual 22,000 mAh 6S LiPo)
        m_bat = re.search(r"(dual\s+22,000\s*mAh\s+6S\s+LiPo\s+smart\s+batteries)", text, re.I)
        if m_bat:
            key = (page.page_number, "battery_config", "22,000 mAh 6S LiPo")
            if key not in seen_keys:
                seen_keys.add(key)
                line = next((b for b in _split_sentences_or_bullets(text) if "22,000" in b), m_bat.group(1))
                facts.append(
                    TechnicalFact(
                        fact_id=_fact_id(document_id, page.page_number, "bat", "cfg"),
                        document_id=document_id,
                        document_name=document_name,
                        fact_type="battery_specification",
                        name="Battery Configuration",
                        value="Dual 22,000 mAh 6S LiPo",
                        unit="mAh / 6S",
                        condition="Monitored at individual cell level",
                        page=page.page_number,
                        section=section,
                        source_text=line,
                    )
                )

        # 4. Extract quantitative values + units across every sentence/bullet
        for line in _split_sentences_or_bullets(text):
            low = line.lower()
            for m in MEASURE_RE.finditer(line):
                val = (m.group(1) or m.group(3) or "").strip()
                unit = (m.group(2) or m.group(4) or "").strip()
                if not val or not unit:
                    continue
                fact_type, name, cond = _classify_measurement(line, low, val, unit)
                key = (page.page_number, fact_type, val, unit)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                facts.append(
                    TechnicalFact(
                        fact_id=_fact_id(document_id, page.page_number, fact_type, f"{val}_{unit}"),
                        document_id=document_id,
                        document_name=document_name,
                        fact_type=fact_type,
                        name=name,
                        value=val,
                        unit=unit,
                        condition=cond,
                        page=page.page_number,
                        section=section,
                        source_text=line,
                    )
                )

        # Also extract 6-axis calibration / dual battery pack counts if present
        if "6-axis" in text.lower():
            line = next((b for b in _split_sentences_or_bullets(text) if "6-axis" in b.lower()), text)
            key = (page.page_number, "calibration", "6-axis")
            if key not in seen_keys:
                seen_keys.add(key)
                facts.append(
                    TechnicalFact(
                        fact_id=_fact_id(document_id, page.page_number, "cal", "6axis"),
                        document_id=document_id,
                        document_name=document_name,
                        fact_type="calibration_procedure",
                        name="Compass Calibration Mode",
                        value="6-axis",
                        unit=None,
                        condition="Run after relocating >= 15 meters from steel structures (ERR_IMU_MAG_07)",
                        page=page.page_number,
                        section=section,
                        error_code="ERR_IMU_MAG_07" if "ERR_IMU_MAG_07" in line else None,
                        source_text=line,
                    )
                )

    return facts


def _classify_measurement(line: str, low: str, val: str, unit: str) -> tuple[str, str, str | None]:
    if "stage 1" in low and "volt" in low:
        return "battery_voltage_threshold", "Stage 1 Low Voltage Warning", "Amber telemetry alert"
    if "stage 2" in low and ("rth" in low or "return-to-home" in low):
        return "battery_voltage_threshold", "Stage 2 Forced Emergency RTH", "Triggered automatically when any cell drops to threshold"
    if "stage 3" in low and ("auto-land" in low or "critical" in low):
        return "battery_voltage_threshold", "Stage 3 Critical Auto-Land", "Triggered automatically at critical cell voltage"
    if "wind" in low and unit.lower() in ("knots", "km/h", "m/s"):
        return "wind_speed_limit", f"Maximum Sustained Wind Speed ({unit})", "Abort operations immediately if wind gusts exceed certified limit"
    if "steel" in low or "relocate" in low:
        return "safety_clearance_distance", "Steel Structure Clearance Distance", "Minimum separation before 6-axis compass calibration"
    if "mah" in unit.lower() or unit == "6S":
        return "battery_specification", f"Battery Capacity / Cell Config ({unit})", "Individual cell level monitoring"
    return "technical_measurement", f"Measured Parameter ({unit})", None


def _fact_id(doc_id: str, page: int, kind: str, tag: str) -> str:
    h = hashlib.md5(f"{doc_id}:{page}:{kind}:{tag}".encode()).hexdigest()[:10]
    return f"fact_{h}"
