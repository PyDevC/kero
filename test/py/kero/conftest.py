import pytest
import pyarrow as pa
import pyarrow.parquet as pq

from kero.arrow import Field, DataSchema, ParquetDataSource, from_parquet

@pytest.fixture
def sample_table() -> pa.Table:
    """Single Chunk PyArrow table for testing."""
    data = {
        "ids": [1, 2, 3, 4],
        "name": ["A", "B", "C", "D"],
        "scores": [10, 20, 30, 40]
    }

    return pa.Table.from_pydict(data)

@pytest.fixture
def sample_field() -> Field:
    """Sample ID field"""
    return Field("id", pa.int32())

@pytest.fixture
def sample_schema(sample_table: pa.Table) -> DataSchema:
    """DataSchema derived from sample_table."""
    return DataSchema.from_arrow(sample_table)

@pytest.fixture
def sample_datasource(sample_table: pa.Table) -> ParquetDataSource:
    """Sample DataSource from sample table."""
    return from_parquet(sample_table, "sample")

@pytest.fixture
def temp_parquet_file(tmp_path, sample_table: pa.Table):
    file_path = tmp_path / "temp_data.parquet"
    pq.write_table(sample_table, file_path)
    return str(file_path)
