"""Descarga concurrente de las particiones oficiales de UCI."""
import asyncio
from pathlib import Path
import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

BASE = "https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/"

def temporal(error: BaseException) -> bool:
    """Indica si el fallo de transporte o estado HTTP permite reintento."""
    return isinstance(error, httpx.TransportError) or (
        isinstance(error, httpx.HTTPStatusError)
        and (error.response.status_code == 429 or error.response.status_code >= 500)
    )

@retry(retry=retry_if_exception(temporal), stop=stop_after_attempt(4),
       wait=wait_exponential(max=8), reraise=True)
async def obtener(client: httpx.AsyncClient, nombre: str) -> bytes:
    """Devuelve los bytes de una partición tras verificar su estado HTTP."""
    response = await client.get(BASE + nombre)
    response.raise_for_status()
    return response.content

async def descargar(destino: Path) -> None:
    """Obtiene ambas particiones antes de escribir los ficheros locales."""
    nombres = ["optdigits.tra", "optdigits.tes"]
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        partes = await asyncio.gather(*(obtener(client, n) for n in nombres))
    destino.mkdir(exist_ok=True, parents=True)
    for nombre, contenido in zip(nombres, partes):
        (destino / nombre).write_bytes(contenido)

if __name__ == "__main__":
    asyncio.run(descargar(Path("data")))
