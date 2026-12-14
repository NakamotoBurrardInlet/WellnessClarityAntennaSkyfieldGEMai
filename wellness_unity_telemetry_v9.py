from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import json
import logging
import math
import os
import re
import signal
import sqlite3
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mne
import numpy as np
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field, field_validator
from scipy.signal import welch
from skyfield.api import Loader, load_constellation_map, position_of_radec, wgs84

# ==============================================================================
# GLOBAL CONSTANTS & SYMBOLIC ALGORITHM TOKENS
# ==============================================================================

DEFAULT_LOG_FILE = Path("telemetry.log")
DEFAULT_MCCOS_FILE = Path("telemetry.mccos")
DEFAULT_DB_FILE = Path("telemetry.db")
DEFAULT_ENV_FILE = Path(".env")

GEMINI_MODEL_DEFAULT = "gemini-2.5-flash"
PRIMARY_ALGORITHM_TOKEN = "-->11%eMc42.00cKw-->"
COUNTER_ALGORITHM_TOKEN = "->e.u21&73l-->"

CONSTELLATION_NAMES: Dict[str, str] = {
    "And": "Andromeda", "Ant": "Antlia", "Aps": "Apus", "Aqr": "Aquarius",
    "Aql": "Aquila", "Ara": "Ara", "Ari": "Aries", "Aur": "Auriga",
    "Boo": "Bootes", "Cae": "Caelum", "Cam": "Camelopardalis", "Cnc": "Cancer",
    "CVn": "Canes Venatici", "CMa": "Canis Major", "CMi": "Canis Minor",
    "Cap": "Capricornus", "Car": "Carina", "Cas": "Cassiopeia", "Cen": "Centaurus",
    "Cep": "Cepheus", "Cet": "Cetus", "Cha": "Chamaeleon", "Cir": "Circinus",
    "Col": "Columba", "Com": "Coma Berenices", "CrA": "Corona Australis",
    "CrB": "Corona Borealis", "Crv": "Corvus", "Crt": "Crater", "Cru": "Crux",
    "Cyg": "Cygnus", "Del": "Delphinus", "Dor": "Dorado", "Dra": "Draco",
    "Equ": "Equuleus", "Eri": "Eridanus", "For": "Fornax", "Gem": "Gemini",
    "Gru": "Grus", "Her": "Hercules", "Hor": "Horologium", "Hya": "Hydra",
    "Hyi": "Hydrus", "Ind": "Indus", "Lac": "Lacerta", "Leo": "Leo",
    "LMi": "Leo Minor", "Lep": "Lepus", "Lib": "Libra", "Lup": "Lupus",
    "Lyn": "Lynx", "Lyr": "Lyra", "Men": "Mensa", "Mic": "Microscopium",
    "Mon": "Monoceros", "Mus": "Musca", "Nor": "Norma", "Oct": "Octans",
    "Oph": "Ophiuchus", "Ori": "Orion", "Pav": "Pavo", "Peg": "Pegasus",
    "Per": "Perseus", "Phe": "Phoenix", "Pic": "Pictor", "Psc": "Pisces",
    "PsA": "Piscis Austrinus", "Pup": "Puppis", "Pyx": "Pyxis", "Ret": "Reticulum",
    "Sge": "Sagitta", "Sgr": "Sagittarius", "Sco": "Scorpius", "Scl": "Sculptor",
    "Sct": "Scutum", "Ser": "Serpens", "Sex": "Sextans", "Tau": "Taurus",
    "Tel": "Telescopium", "Tri": "Triangulum", "Tuc": "Tucana", "UMa": "Ursa Major",
    "UMi": "Ursa Minor", "Vel": "Vela", "Vir": "Virgo", "Vol": "Volans",
    "Vul": "Vulpecula",
}

logger = logging.getLogger("wellness_unity_telemetry_v9")


# ==============================================================================
# ENVIRONMENT, CREDENTIALS & LOGGING UTILITIES
# ==============================================================================

def mask_secret(secret: Optional[str]) -> str:
    if not secret:
        return "<none>"
    if len(secret) <= 10:
        return "***"
    return f"{secret[:6]}...{secret[-4:]}"


def load_dotenv_file(env_path: Path = DEFAULT_ENV_FILE, override_existing: bool = True) -> Dict[str, str]:
    loaded: Dict[str, str] = {}
    if not env_path.is_file():
        return loaded
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if not key:
                continue
            loaded[key] = val
            if override_existing or key not in os.environ:
                os.environ[key] = val
    except OSError as exc:
        logger.debug("Unable to read %s: %s", env_path, exc)
    return loaded


def resolve_api_key(env_path: Path = DEFAULT_ENV_FILE) -> Tuple[Optional[str], str]:
    dotenv_vars = load_dotenv_file(env_path=env_path, override_existing=True)
    for var_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.getenv(var_name, "").strip()
        if val:
            src = f".env:{var_name}" if var_name in dotenv_vars else f"env:{var_name}"
            return val, src
    return None, "none"


def configure_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)

    logger.addHandler(ch)
    logger.addHandler(fh)


# ==============================================================================
# PYDANTIC TELEMETRY, TOKEN & WELLNESS UNITY CONTRACTS
# ==============================================================================

class TokenDifferentialState(BaseModel):
    primary_token: str = Field(default=PRIMARY_ALGORITHM_TOKEN)
    counter_token: str = Field(default=COUNTER_ALGORITHM_TOKEN)
    primary_numeric_invariant: float
    counter_numeric_invariant: float
    differential_coupling: float = Field(ge=0.0, le=1.0)
    phase_residual_rad: float
    hmac_frame_digest: str


class BandPowerReading(BaseModel):
    timestamp_utc: datetime
    channel: str
    theta_hz_4_7: float = Field(ge=0.0)
    alpha_hz_8_12: float = Field(ge=0.0)
    beta_hz_13_30: float = Field(ge=0.0)
    gamma_hz_31_45: float = Field(ge=0.0)
    alpha_beta_ratio: float = Field(ge=0.0)
    spectral_entropy_bits: float = Field(ge=0.0)
    dominant_band: str


class SatellitePassState(BaseModel):
    timestamp_utc: datetime
    satellite_name: str
    altitude_deg: float
    azimuth_deg: float
    distance_km: float = Field(gt=0.0)
    range_rate_km_s: float = Field(default=0.0)
    constellation_code: str
    constellation_name: str
    above_horizon: bool

    @field_validator("azimuth_deg")
    @classmethod
    def normalize_azimuth(cls, value: float) -> float:
        return value % 360.0


class TransistorStageOutput(BaseModel):
    stage_index: int = Field(ge=0)
    gate_state: int = Field(ge=0, le=1)
    drive_current_ma: float = Field(ge=0.0)
    bias_voltage_v: float = Field(ge=0.0)
    wellness_pillar: str
    routing_channel: str


class GroundAntennaStreamPacket(BaseModel):
    stream_id: str
    origin_node: str = "local-terminal"
    skyfield_relay_active: bool = True
    ground_antenna_array: List[str]
    carrier_band_ghz: float = Field(gt=0.0)
    packet_checksum: str


class WellnessUnityAssessment(BaseModel):
    timestamp_utc: datetime
    model_used: str
    thinking_level: str
    mental_wellbeing_clarity: float = Field(ge=0.0, le=1.0)
    environmental_harmony_index: float = Field(ge=0.0, le=1.0)
    community_charity_unity_score: float = Field(ge=0.0, le=1.0)
    obstacle_clearing_progress: float = Field(ge=0.0, le=1.0)
    transistor_sequence: List[TransistorStageOutput]
    antenna_stream: GroundAntennaStreamPacket
    reflection_summary: str
    actionable_wellness_message: str


class PipelineFrame(BaseModel):
    sequence_id: int = Field(ge=0)
    token_state: TokenDifferentialState
    eeg_features: List[BandPowerReading]
    orbital_states: List[SatellitePassState]
    wellness_assessment: Optional[WellnessUnityAssessment] = None


# ==============================================================================
# SYMBOLIC TOKEN DIFFERENTIAL ENGINE
# ==============================================================================

@dataclass(frozen=True)
class ParsedTokenSpec:
    raw: str
    numeric_terms: Tuple[float, ...]
    ascii_sum: int
    invariant_weight: float


class DualTokenDifferentialEngine:
    """Computes deterministic coupling, phase, and HMAC digests between
    `-->11%eMc42.00cKw-->` and `->e.u21&73l-->`."""

    def __init__(
        self,
        primary_token: str = PRIMARY_ALGORITHM_TOKEN,
        counter_token: str = COUNTER_ALGORITHM_TOKEN,
    ) -> None:
        self.primary_spec = self._parse_token(primary_token)
        self.counter_spec = self._parse_token(counter_token)

    @staticmethod
    def _parse_token(token: str) -> ParsedTokenSpec:
        nums = tuple(float(m) for m in re.findall(r"\d+(?:\.\d+)?", token))
        ascii_total = sum(ord(ch) for ch in token)
        num_sum = sum(nums) if nums else 1.0
        invariant = round((num_sum * math.log1p(ascii_total)) / 100.0, 6)
        return ParsedTokenSpec(
            raw=token,
            numeric_terms=nums,
            ascii_sum=ascii_total,
            invariant_weight=invariant,
        )

    def evaluate_step(self, seq_id: int, mean_alpha_beta: float) -> TokenDifferentialState:
        p_val = self.primary_spec.invariant_weight * (1.0 + 0.05 * math.sin(seq_id * 0.25))
        c_val = self.counter_spec.invariant_weight * (1.0 + 0.05 * math.cos(seq_id * 0.25))

        ratio_balance = abs(p_val - c_val) / (abs(p_val) + abs(c_val) + 1e-9)
        coupling = round(
            max(0.0, min(1.0, (1.0 - ratio_balance) * math.tanh(mean_alpha_beta / 2.0 + 0.5))),
            6,
        )
        phase_rad = round(((p_val - c_val) * (seq_id + 1)) % (2.0 * math.pi), 6)

        msg = f"{seq_id}:{self.primary_spec.raw}:{self.counter_spec.raw}:{coupling:.6f}".encode("utf-8")
        digest = hmac.new(self.primary_spec.raw.encode("utf-8"), msg, hashlib.sha256).hexdigest()[:24]

        return TokenDifferentialState(
            primary_token=self.primary_spec.raw,
            counter_token=self.counter_spec.raw,
            primary_numeric_invariant=round(p_val, 6),
            counter_numeric_invariant=round(c_val, 6),
            differential_coupling=coupling,
            phase_residual_rad=phase_rad,
            hmac_frame_digest=digest,
        )


# ==============================================================================
# TRANSISTOR SKYFIELD-TO-GROUND ANTENNA STREAM HANDLER
# ==============================================================================

class TransistorSkyfieldAntennaRouter:
    """Routes local terminal telemetry through simulated transistor stages into a
    structured skyfield-to-ground wireless stream packet for wellness & charity logging."""

    def __init__(self, num_stages: int = 4) -> None:
        self.num_stages = max(2, num_stages)
        self.state_vector = np.zeros(self.num_stages, dtype=np.int32)

    def route_frame(
        self,
        seq_id: int,
        mean_alpha_beta: float,
        visible_sat_count: int,
        token_state: TokenDifferentialState,
        ai_clarity_hint: Optional[float] = None,
        ai_env_hint: Optional[float] = None,
        ai_charity_hint: Optional[float] = None,
    ) -> Tuple[List[TransistorStageOutput], GroundAntennaStreamPacket, float, float, float, float]:
        base_clarity = min(1.0, max(0.0, 0.50 * (mean_alpha_beta / 20.0) + 0.50 * token_state.differential_coupling))
        base_env = min(1.0, max(0.30, 0.65 + 0.25 * math.cos(token_state.phase_residual_rad)))
        base_charity = min(1.0, max(0.35, 0.70 + 0.20 * token_state.differential_coupling))

        clarity_drive = ai_clarity_hint if ai_clarity_hint is not None else base_clarity
        env_drive = ai_env_hint if ai_env_hint is not None else base_env
        charity_drive = ai_charity_hint if ai_charity_hint is not None else base_charity

        pillars = [
            ("Mental Wellbeing & Emotional Grounding", "terminal->transistor-T0->skyfield"),
            ("Environmental Health & Ecological Stewardship", "skyfield->ground-antenna-north"),
            ("Community Charity & Mutual Support Action", "skyfield->ground-antenna-south"),
            ("Clarity Unison & Daily Obstacle Clearing", "ground-antenna-mesh->local-log"),
        ]

        stages: List[TransistorStageOutput] = []
        drives = [clarity_drive, env_drive, charity_drive, 0.5 * (clarity_drive + charity_drive)]

        for idx in range(self.num_stages):
            metric = drives[idx % len(drives)]
            phase_bit = (seq_id + idx + visible_sat_count) % 2
            gate = 1 if (metric >= 0.45 and phase_bit == 1) or (metric > 0.72) else 0
            self.state_vector[idx] = gate

            bias_v = round(1.10 + 0.35 * gate + 0.25 * metric, 3)
            current_ma = round(2.20 + 4.80 * gate * metric, 3)
            pillar, route = pillars[idx % len(pillars)]

            stages.append(
                TransistorStageOutput(
                    stage_index=idx,
                    gate_state=int(gate),
                    drive_current_ma=current_ma,
                    bias_voltage_v=bias_v,
                    wellness_pillar=pillar,
                    routing_channel=route,
                )
            )

        gate_duty = float(np.mean(self.state_vector))
        clarity_score = round(min(1.0, max(0.0, 0.65 * clarity_drive + 0.35 * gate_duty)), 3)
        env_score = round(min(1.0, max(0.0, 0.70 * env_drive + 0.30 * gate_duty)), 3)
        charity_score = round(min(1.0, max(0.0, 0.70 * charity_drive + 0.30 * gate_duty)), 3)
        obstacle_score = round(min(1.0, max(0.0, (clarity_score + env_score + charity_score) / 3.0)), 3)

        checksum_src = f"{seq_id}:{token_state.hmac_frame_digest}:{''.join(map(str, self.state_vector.tolist()))}"
        packet_checksum = hashlib.sha256(checksum_src.encode("utf-8")).hexdigest()[:16]

        stream_packet = GroundAntennaStreamPacket(
            stream_id=f"UNITY-STREAM-{seq_id:06d}",
            origin_node="local-terminal",
            skyfield_relay_active=True,
            ground_antenna_array=["ANT-VAN-NORTH-01", "ANT-VAN-SOUTH-02", "ANT-GLOBAL-ENTRY-03"],
            carrier_band_ghz=round(2.412 + 0.025 * (seq_id % 4), 3),
            packet_checksum=packet_checksum,
        )

        return stages, stream_packet, clarity_score, env_score, charity_score, obstacle_score


# ==============================================================================
# MNE-PYTHON SPECTRAL FEATURE EXTRACTOR
# ==============================================================================

class EEGFeatureExtractor:
    def __init__(self, sfreq: float = 250.0, ch_names: Optional[List[str]] = None) -> None:
        self.sfreq = sfreq
        self.ch_names = ch_names or ["Fp1", "Fp2", "C3", "C4", "Oz"]
        self.info = mne.create_info(ch_names=self.ch_names, sfreq=self.sfreq, ch_types="eeg")

    def build_synthetic_raw(
        self,
        duration_sec: float = 4.0,
        seed: int = 100,
        token_phase: float = 0.0,
    ) -> mne.io.RawArray:
        rng = np.random.default_rng(seed)
        n_samples = int(self.sfreq * duration_sec)
        t = np.arange(n_samples) / self.sfreq

        theta = (3.4e-6 + 1.0e-6 * np.sin(seed * 0.15 + token_phase)) * np.sin(2.0 * np.pi * 6.0 * t)
        alpha = (11.8e-6 + 3.4e-6 * np.cos(seed * 0.20 + token_phase)) * np.sin(2.0 * np.pi * 10.0 * t)
        beta = (4.1e-6 + 1.3e-6 * np.sin(seed * 0.25)) * np.sin(2.0 * np.pi * 20.0 * t)
        gamma = (1.5e-6 + 0.5e-6 * np.cos(seed * 0.30)) * np.sin(2.0 * np.pi * 38.0 * t)
        noise = rng.normal(0.0, 3.1e-6, size=(len(self.ch_names), n_samples))

        raw = mne.io.RawArray(noise + (theta + alpha + beta + gamma)[None, :], self.info, verbose="ERROR")
        raw.filter(l_freq=1.0, h_freq=45.0, verbose="ERROR")
        return raw

    @staticmethod
    def _band_mean(freqs: np.ndarray, psd: np.ndarray, low: float, high: float) -> float:
        mask = (freqs >= low) & (freqs <= high)
        return float(np.mean(psd[mask])) if np.any(mask) else 0.0

    @staticmethod
    def _spectral_entropy(psd: np.ndarray) -> float:
        total = float(np.sum(psd))
        if total <= 0.0:
            return 0.0
        probs = psd / total
        probs = probs[probs > 0.0]
        return float(-np.sum(probs * np.log2(probs)))

    def extract_band_powers(self, raw: mne.io.RawArray) -> List[BandPowerReading]:
        data = raw.get_data()
        now = datetime.now(timezone.utc)
        readings: List[BandPowerReading] = []
        nperseg = min(int(self.sfreq * 2), data.shape[1])

        for idx, ch in enumerate(raw.ch_names):
            freqs, psd = welch(data[idx], fs=self.sfreq, nperseg=nperseg)
            th = self._band_mean(freqs, psd, 4.0, 7.0)
            al = self._band_mean(freqs, psd, 8.0, 12.0)
            be = self._band_mean(freqs, psd, 13.0, 30.0)
            ga = self._band_mean(freqs, psd, 31.0, 45.0)
            ratio = al / be if be > 0.0 else 0.0
            entropy = self._spectral_entropy(psd[(freqs >= 1.0) & (freqs <= 45.0)])
            dom = max(
                {
                    "theta (4-7 Hz)": th,
                    "alpha (8-12 Hz)": al,
                    "beta (13-30 Hz)": be,
                    "gamma (31-45 Hz)": ga,
                }.items(),
                key=lambda kv: kv[1],
            )[0]
            readings.append(
                BandPowerReading(
                    timestamp_utc=now,
                    channel=ch,
                    theta_hz_4_7=th,
                    alpha_hz_8_12=al,
                    beta_hz_13_30=be,
                    gamma_hz_31_45=ga,
                    alpha_beta_ratio=ratio,
                    spectral_entropy_bits=round(entropy, 4),
                    dominant_band=dom,
                )
            )
        return readings


# ==============================================================================
# SKYFIELD ORBITAL & CONSTELLATION TRACKER
# ==============================================================================

class OrbitalTracker:
    def __init__(
        self,
        lat_deg: float = 49.2827,
        lon_deg: float = -123.1207,
        elevation_m: float = 50.0,
        sat_limit: int = 5,
        data_dir: str = "./skyfield_data",
    ) -> None:
        self.sat_limit = max(1, sat_limit)
        self.loader = Loader(data_dir)
        self.ts = self.loader.timescale()
        self.observer = wgs84.latlon(lat_deg, lon_deg, elevation_m=elevation_m)
        self.constellation_map = load_constellation_map()
        self.satellites = self._load_stations()

    def _load_stations(self) -> List[Any]:
        url = "https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=tle"
        try:
            sats = self.loader.tle_file(url, filename="stations.tle", reload=False)
            return sats[: self.sat_limit]
        except Exception as exc:
            logger.warning("TLE fetch fallback (%s); continuing with empty orbital pass list.", exc)
            return []

    def poll_orbital_states(self) -> List[SatellitePassState]:
        t_now = self.ts.now()
        t_next = self.ts.tt_jd(t_now.tt + 1.0 / 86400.0)
        dt_utc = datetime.now(timezone.utc)
        states: List[SatellitePassState] = []

        for sat in self.satellites:
            topo = (sat - self.observer).at(t_now)
            alt, az, dist = topo.altaz()
            ra, dec, _ = topo.radec()
            dist_next = float((sat - self.observer).at(t_next).altaz()[2].km)
            dist_now = float(dist.km)
            code = str(
                self.constellation_map(position_of_radec(ra_hours=ra.hours, dec_degrees=dec.degrees))
            )
            alt_deg = float(alt.degrees)

            states.append(
                SatellitePassState(
                    timestamp_utc=dt_utc,
                    satellite_name=sat.name,
                    altitude_deg=alt_deg,
                    azimuth_deg=float(az.degrees),
                    distance_km=dist_now,
                    range_rate_km_s=dist_next - dist_now,
                    constellation_code=code,
                    constellation_name=CONSTELLATION_NAMES.get(code, code),
                    above_horizon=alt_deg > 0.0,
                )
            )
        return states


# ==============================================================================
# GEMINI 2.5 FLASH WELLNESS, CHARITY & CLARITY SYNTHESIS ENGINE
# ==============================================================================

class GeminiWellnessUnityEngine:
    """Synthesizes supportive, grounded reflections on mental wellbeing, environmental
    health, community charity, and daily clarity using gemini-2.5-flash."""

    def __init__(
        self,
        model: str = GEMINI_MODEL_DEFAULT,
        thinking_level: str = "MEDIUM",
        env_path: Path = DEFAULT_ENV_FILE,
    ) -> None:
        self.api_key, self.key_source = resolve_api_key(env_path=env_path)
        self.model = model or GEMINI_MODEL_DEFAULT
        self.thinking_level = thinking_level.upper()
        self.router = TransistorSkyfieldAntennaRouter(num_stages=4)
        self.client: Optional[genai.Client] = (
            genai.Client(api_key=self.api_key, http_options=types.HttpOptions(api_version="v1beta"))
            if self.api_key
            else None
        )
        self._blocked_until: float = 0.0
        self._backoff_sec: float = 20.0

    def _thinking_config(self) -> types.ThinkingConfig:
        budgets = {"LOW": 512, "MEDIUM": 2048, "HIGH": 8192, "XHIGH": 16384}
        if "2.5" in self.model:
            return types.ThinkingConfig(
                include_thoughts=True, thinking_budget=budgets.get(self.thinking_level, 2048)
            )
        return types.ThinkingConfig(include_thoughts=True, thinking_level=self.thinking_level)

    @staticmethod
    def _split_response(response: types.GenerateContentResponse) -> Tuple[str, str]:
        thoughts: List[str] = []
        answers: List[str] = []
        for cand in response.candidates or []:
            if not cand.content or not cand.content.parts:
                continue
            for part in cand.content.parts:
                txt = getattr(part, "text", None)
                if not txt:
                    continue
                if getattr(part, "thought", False):
                    thoughts.append(txt.strip())
                else:
                    answers.append(txt.strip())
        return "\n".join(thoughts).strip(), "\n".join(answers).strip()

    def _call_gemini_sync(self, payload: Dict[str, Any], token_state: TokenDifferentialState) -> WellnessUnityAssessment:
        now = datetime.now(timezone.utc)
        mean_ratio = float(np.mean([e["ratio"] for e in payload["eeg"]])) if payload["eeg"] else 1.0
        visible_sats = sum(1 for s in payload["satellites"] if s["up"])

        prompt = (
            "You are a compassionate, grounded wellness and community-support advisor powered by gemini-2.5-flash. "
            "Given this telemetry frame, provide encouraging, practical guidance focused on mental wellbeing, "
            "environmental stewardship, community charity, and clearing everyday obstacles with calm clarity. "
            "Return ONLY valid JSON matching:\n"
            '{"mental_wellbeing_clarity": 0.85, "environmental_harmony_index": 0.83, '
            '"community_charity_unity_score": 0.86, '
            '"actionable_wellness_message": "encouraging, practical message for mental health, environment, and charity"}\n'
            f"Telemetry Frame:\n{json.dumps(payload)}"
        )

        ai_clarity: Optional[float] = None
        ai_env: Optional[float] = None
        ai_charity: Optional[float] = None
        thought_summary = ""
        message_text = ""

        if self.client and time.monotonic() >= self._blocked_until:
            try:
                resp = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.25,
                        response_mime_type="application/json",
                        thinking_config=self._thinking_config(),
                    ),
                )
                self._backoff_sec = 20.0
                thought_summary, raw_ans = self._split_response(resp)
                parsed = json.loads(raw_ans) if raw_ans else {}
                ai_clarity = max(0.0, min(1.0, float(parsed.get("mental_wellbeing_clarity", 0.82))))
                ai_env = max(0.0, min(1.0, float(parsed.get("environmental_harmony_index", 0.80))))
                ai_charity = max(0.0, min(1.0, float(parsed.get("community_charity_unity_score", 0.84))))
                message_text = str(
                    parsed.get(
                        "actionable_wellness_message",
                        raw_ans or "Stay grounded, care for your surroundings, and share kindness in your community.",
                    )
                )
            except genai_errors.ClientError as exc:
                code = getattr(exc, "code", None)
                if code in (403, 404):
                    self._blocked_until = time.monotonic() + self._backoff_sec
                    self._backoff_sec = min(240.0, self._backoff_sec * 2.0)
                message_text = (
                    f"Local wellness guidance active ({code or 'ClientError'}): take a calm breath, "
                    "keep your space clean, and offer steady support to those around you."
                )
            except Exception as exc:
                message_text = (
                    f"Local wellness guidance active ({exc}): take a calm breath, "
                    "keep your space clean, and offer steady support to those around you."
                )
        else:
            message_text = (
                "Unified wellness mode: steady breathing for mental clarity, care for the local environment, "
                "and practical generosity in community charity."
            )

        stages, packet, clarity_s, env_s, charity_s, obstacle_s = self.router.route_frame(
            seq_id=int(payload["sequence_id"]),
            mean_alpha_beta=mean_ratio,
            visible_sat_count=visible_sats,
            token_state=token_state,
            ai_clarity_hint=ai_clarity,
            ai_env_hint=ai_env,
            ai_charity_hint=ai_charity,
        )

        return WellnessUnityAssessment(
            timestamp_utc=now,
            model_used=self.model,
            thinking_level=self.thinking_level,
            mental_wellbeing_clarity=clarity_s,
            environmental_harmony_index=env_s,
            community_charity_unity_score=charity_s,
            obstacle_clearing_progress=obstacle_s,
            transistor_sequence=stages,
            antenna_stream=packet,
            reflection_summary=(
                thought_summary
                or f"alpha_beta={mean_ratio:.2f} | coupling={token_state.differential_coupling:.3f} | sats={visible_sats}"
            ),
            actionable_wellness_message=message_text,
        )

    async def evaluate_frame(self, frame: PipelineFrame) -> WellnessUnityAssessment:
        payload: Dict[str, Any] = {
            "sequence_id": frame.sequence_id,
            "token_differential": frame.token_state.model_dump(),
            "eeg": [
                {
                    "ch": r.channel,
                    "ratio": round(r.alpha_beta_ratio, 3),
                    "entropy": r.spectral_entropy_bits,
                    "dom": r.dominant_band,
                }
                for r in frame.eeg_features
            ],
            "satellites": [
                {"name": s.satellite_name, "up": s.above_horizon, "alt": round(s.altitude_deg, 2)}
                for s in frame.orbital_states
            ],
        }
        return await asyncio.to_thread(self._call_gemini_sync, payload, frame.token_state)


# ==============================================================================
# DUAL SQLITE (WAL) + MCCOS JSONL PERSISTENCE STORE
# ==============================================================================

class TelemetryStore:
    def __init__(self, mccos_path: Path, db_path: Path) -> None:
        self.mccos_path = mccos_path
        self.db_path = db_path
        self.mccos_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_db()

    def _init_db(self) -> None:
        with self.conn:
            self.conn.execute("PRAGMA journal_mode=WAL;")
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS wellness_unity_frames (
                    sequence_id INTEGER PRIMARY KEY,
                    recorded_at_utc TEXT NOT NULL,
                    primary_token TEXT NOT NULL,
                    counter_token TEXT NOT NULL,
                    differential_coupling REAL NOT NULL,
                    hmac_digest TEXT NOT NULL,
                    stream_id TEXT NOT NULL,
                    mental_wellbeing_clarity REAL NOT NULL,
                    environmental_harmony_index REAL NOT NULL,
                    community_charity_unity_score REAL NOT NULL,
                    obstacle_clearing_progress REAL NOT NULL,
                    wellness_message TEXT NOT NULL
                )
                """
            )

    def next_seq_id(self) -> int:
        row = self.conn.execute(
            "SELECT COALESCE(MAX(sequence_id), -1) + 1 FROM wellness_unity_frames"
        ).fetchone()
        return int(row[0]) if row else 0

    def write_frame(self, frame: PipelineFrame) -> None:
        plan = frame.wellness_assessment
        tok = frame.token_state
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO wellness_unity_frames (
                    sequence_id, recorded_at_utc, primary_token, counter_token,
                    differential_coupling, hmac_digest, stream_id,
                    mental_wellbeing_clarity, environmental_harmony_index,
                    community_charity_unity_score, obstacle_clearing_progress,
                    wellness_message
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    frame.sequence_id,
                    datetime.now(timezone.utc).isoformat(),
                    tok.primary_token,
                    tok.counter_token,
                    tok.differential_coupling,
                    tok.hmac_frame_digest,
                    plan.antenna_stream.stream_id if plan else f"UNITY-STREAM-{frame.sequence_id:06d}",
                    plan.mental_wellbeing_clarity if plan else 0.0,
                    plan.environmental_harmony_index if plan else 0.0,
                    plan.community_charity_unity_score if plan else 0.0,
                    plan.obstacle_clearing_progress if plan else 0.0,
                    plan.actionable_wellness_message if plan else "",
                ),
            )
        with self.mccos_path.open("a", encoding="utf-8") as fh:
            fh.write(frame.model_dump_json() + "\n")

    def close(self) -> None:
        self.conn.close()


# ==============================================================================
# TERMINAL RENDERING & CONTINUOUS MAIN LOOP
# ==============================================================================

def log_frame_terminal(frame: PipelineFrame) -> None:
    tok = frame.token_state
    plan = frame.wellness_assessment
    logger.info(
        "=== Frame #%d | Token [%s] vs [%s] | coupling=%.4f | phase=%.3f rad | hmac=%s ===",
        frame.sequence_id,
        tok.primary_token,
        tok.counter_token,
        tok.differential_coupling,
        tok.phase_residual_rad,
        tok.hmac_frame_digest,
    )
    for r in frame.eeg_features:
        logger.info(
            "  [MNE] %-4s | a/b=%.2f | entropy=%.2f bits | dominant=%s",
            r.channel,
            r.alpha_beta_ratio,
            r.spectral_entropy_bits,
            r.dominant_band,
        )
    for s in frame.orbital_states:
        logger.info(
            "  [SKY] %-18s | %s | alt=%.2f deg | az=%.1f deg | const=%s",
            s.satellite_name,
            "UP" if s.above_horizon else "DOWN",
            s.altitude_deg,
            s.azimuth_deg,
            s.constellation_code,
        )
    if plan:
        gates = "".join(str(st.gate_state) for st in plan.transistor_sequence)
        logger.info(
            "  [WELLNESS:%s] clarity=%.2f | env=%.2f | charity=%.2f | clear_obstacles=%.2f | gates=[%s]",
            plan.model_used,
            plan.mental_wellbeing_clarity,
            plan.environmental_harmony_index,
            plan.community_charity_unity_score,
            plan.obstacle_clearing_progress,
            gates,
        )
        logger.info(
            "  [STREAM] %s | origin=%s | band=%.3f GHz | antennas=%s | checksum=%s",
            plan.antenna_stream.stream_id,
            plan.antenna_stream.origin_node,
            plan.antenna_stream.carrier_band_ghz,
            ",".join(plan.antenna_stream.ground_antenna_array),
            plan.antenna_stream.packet_checksum,
        )
        for st in plan.transistor_sequence:
            logger.info(
                "    -> T%d gate=%d V=%.2fV I=%.2fmA | %s [%s]",
                st.stage_index,
                st.gate_state,
                st.bias_voltage_v,
                st.drive_current_ma,
                st.wellness_pillar,
                st.routing_channel,
            )
        logger.info("  [SUPPORT] %s", plan.actionable_wellness_message)


async def run_loop(
    interval_sec: float = 1.0,
    lat_deg: float = 49.2827,
    lon_deg: float = -123.1207,
    elevation_m: float = 50.0,
    sat_limit: int = 5,
    model: str = GEMINI_MODEL_DEFAULT,
    thinking_level: str = "MEDIUM",
    primary_token: str = PRIMARY_ALGORITHM_TOKEN,
    counter_token: str = COUNTER_ALGORITHM_TOKEN,
    max_frames: int = 0,
    env_file: Path = DEFAULT_ENV_FILE,
    log_file: Path = DEFAULT_LOG_FILE,
    mccos_file: Path = DEFAULT_MCCOS_FILE,
    db_file: Path = DEFAULT_DB_FILE,
) -> None:
    configure_logging(log_file)
    token_engine = DualTokenDifferentialEngine(primary_token=primary_token, counter_token=counter_token)
    ai_engine = GeminiWellnessUnityEngine(model=model, thinking_level=thinking_level, env_path=env_file)
    eeg = EEGFeatureExtractor()
    orbital = OrbitalTracker(lat_deg=lat_deg, lon_deg=lon_deg, elevation_m=elevation_m, sat_limit=sat_limit)
    store = TelemetryStore(mccos_path=mccos_file, db_path=db_file)

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except (NotImplementedError, ValueError):
            pass

    seq_id = store.next_seq_id()
    processed = 0
    logger.info(
        "Starting Wellness & Unity Skyfield-to-Antenna Engine v9 (model=%s, key=%s, src=%s, primary=%s, counter=%s)",
        model,
        mask_secret(ai_engine.api_key),
        ai_engine.key_source,
        primary_token,
        counter_token,
    )

    try:
        while not stop_event.is_set():
            prelim_token = token_engine.evaluate_step(seq_id=seq_id, mean_alpha_beta=1.0)
            raw = eeg.build_synthetic_raw(seed=100 + seq_id, token_phase=prelim_token.phase_residual_rad)
            readings = eeg.extract_band_powers(raw)
            mean_ab = float(np.mean([r.alpha_beta_ratio for r in readings])) if readings else 1.0
            token_state = token_engine.evaluate_step(seq_id=seq_id, mean_alpha_beta=mean_ab)

            states = orbital.poll_orbital_states()
            frame = PipelineFrame(
                sequence_id=seq_id,
                token_state=token_state,
                eeg_features=readings,
                orbital_states=states,
            )
            frame.wellness_assessment = await ai_engine.evaluate_frame(frame)
            log_frame_terminal(frame)
            await asyncio.to_thread(store.write_frame, frame)

            seq_id += 1
            processed += 1
            if max_frames > 0 and processed >= max_frames:
                logger.info("Reached requested --max-frames=%d; shutting down cleanly.", max_frames)
                break

            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval_sec)
            except asyncio.TimeoutError:
                pass
    finally:
        store.close()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    load_dotenv_file(DEFAULT_ENV_FILE, override_existing=True)
    parser = argparse.ArgumentParser(
        description="Wellness, Environmental Harmony & Charity Skyfield-to-Antenna Telemetry Engine"
    )
    parser.add_argument("--interval", type=float, default=float(os.getenv("TELEMETRY_INTERVAL_SEC", "1.0")))
    parser.add_argument("--lat", type=float, default=float(os.getenv("OBSERVER_LAT_DEG", "49.2827")))
    parser.add_argument("--lon", type=float, default=float(os.getenv("OBSERVER_LON_DEG", "-123.1207")))
    parser.add_argument("--elev", type=float, default=float(os.getenv("OBSERVER_ELEVATION_M", "50.0")))
    parser.add_argument("--sat-limit", type=int, default=int(os.getenv("SAT_LIMIT", "5")))
    parser.add_argument("--model", type=str, default=os.getenv("GEMINI_MODEL", GEMINI_MODEL_DEFAULT))
    parser.add_argument("--thinking-level", type=str, default=os.getenv("THINKING_LEVEL", "MEDIUM"))
    parser.add_argument("--primary-token", type=str, default=PRIMARY_ALGORITHM_TOKEN)
    parser.add_argument("--counter-token", type=str, default=COUNTER_ALGORITHM_TOKEN)
    parser.add_argument("--max-frames", type=int, default=0, help="Run N frames then exit (0 = continuous)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    try:
        asyncio.run(
            run_loop(
                interval_sec=args.interval,
                lat_deg=args.lat,
                lon_deg=args.lon,
                elevation_m=args.elev,
                sat_limit=args.sat_limit,
                model=args.model,
                thinking_level=args.thinking_level,
                primary_token=args.primary_token,
                counter_token=args.counter_token,
                max_frames=args.max_frames,
            )
        )
    except KeyboardInterrupt:
        pass
