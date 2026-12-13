"""Every neural configuration of the paper (results/manifest.csv), with the selected
hyperparameters of Table 5. GBDT configurations are run by src/gbdt.py."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Config:
    model: str = "orca"           # orca | liu_bert | wang_cnn | long_lstm | kirilin_strube | alhindi
    protocol: str = "standard"    # standard | disjoint
    speaker: str = "full"         # none | categorical | full (categorical + credit history)
    use_name: bool = True         # False: the name field is always "missing" (zero vector)
    p_id: float = 0.15            # speaker-identity dropout
    credit: str = "oof"           # oof | raw (diagnostic: label-inclusive counts as distributed)
    coral: bool = True            # CORAL head (training loss with weight lam, and prediction head)
    lam: float = 0.5
    fusion: str = "distill"       # none | zero (zero-at-inference) | distill (teacher-student)
    weight: str = "eq18"          # uniform | eq18 | prob (1+a c) | decisive (1+a u) | class
    alpha: float = 2.0
    mu: float = 2.0
    tau: float = 2.0
    # optimisation (Table 5; non-transformer baselines override in train.py)
    lr_backbone: float = 2e-5
    lr_other: float = 1e-3
    batch_size: int = 16
    max_epochs: int = 15
    patience: int = 5
    claim_len: int = 128
    cot_len: int = 512


ORCA = Config()
NO_LLM = replace(ORCA, fusion="none", weight="uniform")             # = + MGSM (categorical + OOF credit)
TEXT = replace(NO_LLM, speaker="none", coral=False, p_id=0.0)       # RoBERTa-base (text only)
BASE = dict(fusion="none", weight="uniform", speaker="none", coral=False, p_id=0.0)

CONFIGS = {
    # Table 7 (a)/(b)
    "roberta_base": TEXT,
    "orca": ORCA,
    "liu_bert": replace(ORCA, model="liu_bert", coral=False, fusion="none", weight="uniform", p_id=0.0),
    "wang_cnn": replace(ORCA, model="wang_cnn", coral=False, fusion="none", weight="uniform", p_id=0.0),
    "long_lstm": replace(ORCA, model="long_lstm", coral=False, fusion="none", weight="uniform", p_id=0.0),
    "kirilin_strube": replace(ORCA, model="kirilin_strube", coral=False, fusion="none", weight="uniform", p_id=0.0),
    "alhindi": replace(ORCA, model="alhindi", coral=False, fusion="none", weight="uniform", p_id=0.0),
    # Table 7 (c): diagnostic
    "orca_raw": replace(ORCA, credit="raw"),
    # Table 9: incremental
    "roberta_coral": replace(TEXT, coral=True),
    "mgsm_categorical": replace(NO_LLM, speaker="categorical"),
    "mgsm_full": NO_LLM,
    "latm_weight_only": replace(NO_LLM, weight="eq18"),
    # Table 9: leave-one-out
    "orca_wo_coral": replace(ORCA, coral=False),
    "orca_wo_mgsm": replace(ORCA, speaker="none", p_id=0.0),
    "orca_wo_name": replace(ORCA, use_name=False, p_id=0.0),
    "orca_wo_iddrop": replace(ORCA, p_id=0.0),
    # Table 10: LATM design
    "none_class_reweight": replace(NO_LLM, weight="class"),
    "none_prob_weight": replace(NO_LLM, weight="prob"),
    "none_decisive_unnorm": replace(NO_LLM, weight="decisive"),
    "zero_uniform": replace(ORCA, fusion="zero", weight="uniform"),
    "zero_eq18": replace(ORCA, fusion="zero", weight="eq18"),
    "distill_uniform": replace(ORCA, weight="uniform"),
    # Table 12: speaker-disjoint partitions
    "roberta_base_disjoint": replace(TEXT, protocol="disjoint"),
    "orca_wo_name_disjoint": replace(ORCA, use_name=False, p_id=0.0, protocol="disjoint"),
    "orca_disjoint": replace(ORCA, protocol="disjoint"),
}

TRANSFORMER_MODELS = {"orca", "liu_bert"}
