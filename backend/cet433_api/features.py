"""UNSW-NB15 ordered inference schema from the checked-in dataset manifest."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints


Category = Annotated[str, StringConstraints(min_length=1, max_length=32, strip_whitespace=True)]
Counter = Annotated[int, Field(ge=-(2**63), le=2**63 - 1)]


class UNSWFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    dur: FiniteFloat | None
    proto: Category | None
    service: Category | None
    state: Category | None
    spkts: Counter | None
    dpkts: Counter | None
    sbytes: Counter | None
    dbytes: Counter | None
    rate: FiniteFloat | None
    sttl: Counter | None
    dttl: Counter | None
    sload: FiniteFloat | None
    dload: FiniteFloat | None
    sloss: Counter | None
    dloss: Counter | None
    sinpkt: FiniteFloat | None
    dinpkt: FiniteFloat | None
    sjit: FiniteFloat | None
    djit: FiniteFloat | None
    swin: Counter | None
    stcpb: Counter | None
    dtcpb: Counter | None
    dwin: Counter | None
    tcprtt: FiniteFloat | None
    synack: FiniteFloat | None
    ackdat: FiniteFloat | None
    smean: Counter | None
    dmean: Counter | None
    trans_depth: Counter | None
    response_body_len: Counter | None
    ct_srv_src: Counter | None
    ct_state_ttl: Counter | None
    ct_dst_ltm: Counter | None
    ct_src_dport_ltm: Counter | None
    ct_dst_sport_ltm: Counter | None
    ct_dst_src_ltm: Counter | None
    is_ftp_login: Counter | None
    ct_ftp_cmd: Counter | None
    ct_flw_http_mthd: Counter | None
    ct_src_ltm: Counter | None
    ct_srv_dst: Counter | None
    is_sm_ips_ports: Counter | None

    def ordered_values(self) -> tuple[str | int | float | None, ...]:
        return tuple(getattr(self, name) for name in FEATURE_COLUMNS)


FEATURE_COLUMNS = tuple(UNSWFeatures.model_fields)
FEATURE_SCHEMA = "unsw-nb15-42-v1"
ATTACK_FAMILIES = (
    "Normal", "Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers",
    "Generic", "Reconnaissance", "Shellcode", "Worms",
)
