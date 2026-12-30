from typing import Annotated
from tooldef import tool, Record, H, attempt, fail, sort_by
from dev import models_storage, sys_storage, SysStorage, StorageModel

class DiskAnswer(Record):
    whole: SysStorage | None
    total_bytes: Annotated[int, H(label="Models total", unit="bytes")]
    model_count: Annotated[int, H(label="Models")]
    models: list[StorageModel]

@tool(columns=["total_bytes", "model_count"])
def disk() -> DiskAnswer:
    """Space the models take, and the whole disk."""
    models = models_storage()
    whole = attempt(sys_storage())
    if whole.failed and whole.kind != "not-found":
        fail(whole.kind, whole.message)
    return DiskAnswer(whole=whole.value if whole.ok else None,
                      total_bytes=models.total_size_bytes, model_count=models.model_count,
                      models=sort_by(models.models, "size_bytes", reverse=False))
