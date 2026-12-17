"""SubMerge 在线复用控制面；不依赖具体推理引擎或向量数据库。"""

from .candidate_index import CandidateIndex
from .coordinator import CacheCoordinator, CoordinatorConfig
from .metadata import MetadataConflict, MetadataStore
from .schema import (CacheEntry, CacheEntryState, Candidate, ContextChunk, Cohort,
                     PrefixMatch, PromptEnvelope, ReuseMode, ReusePlan)
from .state_pool import StateLease, StatePool

__all__ = [
    "CacheCoordinator", "CacheEntry", "CacheEntryState", "Candidate", "CandidateIndex",
    "ContextChunk", "Cohort", "CoordinatorConfig", "MetadataConflict", "MetadataStore",
    "PrefixMatch", "PromptEnvelope", "ReuseMode", "ReusePlan", "StateLease", "StatePool",
]
