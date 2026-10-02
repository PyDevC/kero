import os
from abc import ABC, abstractmethod
from typing_extensions import override
from typing import (
    Any, Dict, Iterator, List, Union, overload
)

import pyarrow as pa
from pyarrow.parquet import read_table


class Field:
    """PyArrow Compatible Schema Field.

    Parameters
    ----------
    name : str
        Name of the field.
    dtype : Any
        PyArrow data type for the field.

    Attributes
    ----------
    name : str
        Name of the field.
    dtype : Any
        PyArrow data type.
    """
    def __init__(self, name: str, dtype: Any):
        self.name = name
        self.dtype = dtype

    def to_arrow(self) -> pa.Field:
        """Convert Field to pyarrow.Field.

        Returns
        -------
        pa.Field
            pyarrow.Field from Field.

        Raises
        ------
        TypeError
            if `self.dtype` is not isinstance of `pyarrow.DataType`.
        """
        if not isinstance(self.dtype, pa.DataType):
            raise TypeError(f"Data type of given field '{type(self.dtype)}' is not of type pyarrow.DataType")

        return pa.field(self.name, self.dtype)


class DataSchema:
    """"""
    def __init__(self, fields: List[Field]):
        self.fields = fields

    @classmethod
    def from_arrow(cls, arrow_table: pa.Table):
        arrow_schema = arrow_table.schema
        fields = [Field(f.name, f.type) for f in arrow_schema]
        return cls(fields)

    def to_arrow(self) -> pa.Schema:
        return pa.schema([f.to_arrow() for f in self.fields])

    def project(self, indices: list[int]) -> "DataSchema":
        return DataSchema([self.fields[i] for i in indices])

    def select(self, names: list[str]) -> "DataSchema":
        f = []
        for name in names:
            matches = [field for field in self.fields if name == field.name]
            if len(matches) == 1:
                f.append(matches[0])
            else:
                raise KeyError("field not found in schema")

        return DataSchema(f)


class DataSource(ABC):
    """"""
    @overload
    @abstractmethod
    def schema(self) -> Dict[str, DataSchema]: ...

    @overload
    @abstractmethod
    def schema(self, table_name: str) -> DataSchema: ...

    @abstractmethod
    def schema(self, table_name: str | None = None) -> Union[Dict[str, DataSchema], DataSchema]: ...


class ParquetDataSource(DataSource):
    """"""
    def __init__(self, tables: Dict[str, pa.Table] | None = None):
        if tables is not None:
            self.tables = tables
        else:
            self.tables: Dict[str, pa.Table] = dict()

        self.schemas = { 
            name : DataSchema.from_arrow(table.schema) 
            for name, table in self.tables.items() 
        }

    def __len__(self) -> int:
        return len(self.schemas)

    def __getitem__(self, name: str) -> pa.Table:
        return self.tables[name]

    def __contains__(self, name: str) -> bool:
        return name in self.tables

    def __iter__(self) -> Iterator:
        return iter(self.tables)

    def get_table_as_arrays(self, name: str):
        for col in self.__getitem__(name).columns:
            if col.num_chunks == 1:
                yield col.chunk(0).to_numpy(zero_copy_only=True)
            else:
                yield col.to_numpy(zero_copy_only=False)

    @overload
    def schema(self) -> Dict[str, DataSchema]: ...

    @overload
    def schema(self, table_name: str) -> DataSchema: ...

    @override
    def schema(self, table_name: str | None = None) -> Union[Dict[str, DataSchema], DataSchema]:
        """"""
        if table_name is not None:
            if table_name in self.schemas.keys():
                return self.schemas[table_name]
            else:
                raise KeyError(f"Table not found in Data Source with name '{table_name}'")

        return self.schemas

    def table(self, table_name: str | None = None) -> Union[Dict[str, pa.Table], pa.Table]:
        """"""
        if table_name is not None:
            if table_name in self.tables.keys():
                return self.__getitem__(table_name)
            else:
                raise KeyError(f"Table not found in Data Source with name '{table_name}'")

        return self.tables


def datasource_from_parquet(pq_file, table_name: str | None = None):
    """Generate a datasource from a parquet file."""
    table: pa.Table = read_table(pq_file)
    if table_name is None:
        basename = os.path.basename(pq_file)
        filename = os.path.splitext(basename)
        table_name = filename[0]

    return from_parquet(table, table_name) # type: ignore [incorrect type]

def from_parquet(table: pa.Table, table_name: str):
    """Generate a datasource from a parquet table."""
    return ParquetDataSource({ table_name : table })
