from pydantic import BaseModel


class FetchDSConfig(BaseModel):
    name: str
    pat: str
    revision: str = "main"
    n_files: int | None = None
    