"""Contratos, ingesta aislada y entrenamiento sobre muestras UCI reales."""
import asyncio
import json
from pathlib import Path
from unittest.mock import MagicMock
import httpx
import pytest
import torch
from pydantic import ValidationError
from src.ingesta import cliente_api as api
from src.ingesta.esquemas import Muestra
from src.procesamiento.etl_pipeline import preparar
from src.modelos.arquitectura import Lector
from src.modelos.entrenamiento import entrenar

@pytest.mark.parametrize("pixels", [None, [], [0]*63, [17]*64, [-1]*64])
def test_contrato(pixels: list[int] | None) -> None:
    with pytest.raises(ValidationError):
        Muestra.model_validate(dict(etiqueta=0, pixeles=pixels))

@pytest.mark.parametrize("status,expected", [(429, True),(500,True),(404,False)])
def test_retry(status: int, expected: bool) -> None:
    response = httpx.Response(status, request=httpx.Request("GET","https://example.org"))
    assert api.temporal(httpx.HTTPStatusError("", request=response.request,response=response)) == expected

def test_descarga(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    handler = MagicMock(return_value=httpx.Response(200,content=b"uci"))
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(api.httpx,"AsyncClient",lambda **kwargs: client)
    asyncio.run(api.descargar(tmp_path))
    assert handler.call_count == 2
    assert (tmp_path/"optdigits.tra").read_bytes() == b"uci"

@pytest.fixture(scope="session")
def muestra() -> list[str]:
    """Recupera diez registros UCI incluidos para pruebas sin conexión."""
    return Path("tests/muestras.txt").read_text().splitlines()

def test_pipeline(tmp_path: Path, muestra: list[str]) -> None:
    for ext in ["tra","tes"]:
        (tmp_path/f"optdigits.{ext}").write_text("\n".join(muestra))
    df = preparar(tmp_path)
    assert len(df) == 2*len(muestra)
    entrenar(tmp_path,tmp_path,epochs=1)
    assert len(json.loads((tmp_path/"pesos.json").read_text())) == 3

def test_tensor() -> None:
    torch.manual_seed(7)
    a = Lector().eval()
    torch.manual_seed(7)
    b = Lector().eval()
    x = torch.zeros(2,64)
    assert a(x).shape == (2,10)
    assert torch.isfinite(a(x)).all()
    assert torch.equal(a(x),b(x))
