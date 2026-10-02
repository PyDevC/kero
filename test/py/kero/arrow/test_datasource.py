import pytest
import pyarrow as pa

from kero.arrow import Field, DataSchema

def test_field_conversion(sample_field):
    """Test successful conversion of schema field to pyarrow.Field."""
    arrow_field = sample_field.to_arrow()

    assert isinstance(arrow_field, pa.Field)
    assert arrow_field.name == sample_field.name
    assert arrow_field.type == sample_field.dtype

def test_field_invalid_conversion():
    """Test incorrect pyarrow.DataType conversion, to raise error."""
    invalid_field = Field("bad", int)

    with pytest.raises(TypeError):
        invalid_field.to_arrow()

def test_schema_from_arrow(sample_table):
    schema = DataSchema.from_arrow(sample_table) 
    fields = schema.fields

    assert fields[0].name == "ids"
    assert fields[1].name == "name"
    assert fields[2].name == "scores"

    assert fields[0].dtype == pa.int64()
    assert fields[1].dtype == pa.string()
    assert fields[2].dtype == pa.int64()

def test_schema_to_arrow(sample_schema):
    arrow_schema: pa.Schema = sample_schema.to_arrow()

    for s_field in sample_schema.fields:
        a_field = arrow_schema.field(s_field.name)
        assert a_field.type == s_field.dtype

def test_schema_projection(sample_schema):
    """Test projecting a subset of fields by their indices."""
    projected_schema = sample_schema.project([0, 2])
    
    assert len(projected_schema.fields) == 2
    assert projected_schema.fields[0].name == sample_schema.fields[0].name
    assert projected_schema.fields[1].name == sample_schema.fields[2].name

def test_schema_select_success(sample_schema):
    """Test selecting fields by their string names."""
    selected_schema = sample_schema.select(["name", "scores"])
    
    assert len(selected_schema.fields) == 2
    assert selected_schema.fields[0].name == "name"
    assert selected_schema.fields[1].name == "scores"

def test_schema_select_missing_field_error(sample_schema):
    """Test that selecting a non-existent field name raises a KeyError."""
    with pytest.raises(KeyError):
        sample_schema.select(["non_existent_column"])
