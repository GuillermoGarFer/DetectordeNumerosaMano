"""Valida las filas originales sin mezclar escritores entre train y test."""
import csv
from collections.abc import Iterator
from pathlib import Path
import numpy as np
import pandas as pd
from src.ingesta.esquemas import Muestra

def registros(path: Path) -> Iterator[list[int]]:
    """Produce una fila validada por imagen sin cargar el CSV completo."""
    with path.open(newline="") as stream:
        for row in csv.reader(stream):
            muestra = Muestra(etiqueta=int(row[-1]), pixeles=list(map(int, row[:-1])))
            yield [*muestra.pixeles, muestra.etiqueta]

def preparar(folder: Path) -> pd.DataFrame:
    """Fusiona estadísticas de clase aprendidas solo en entrenamiento."""
    columnas = [f"p{i}" for i in range(64)]
    partes = []
    for extension, grupo in [("tra", "train"), ("tes", "test")]:
        df = pd.DataFrame(registros(folder / f"optdigits.{extension}"),
                          columns=[*columnas, "etiqueta"]).astype("uint8")
        df["grupo"] = grupo
        df["energia"] = np.linalg.norm(df.loc[:, columnas].to_numpy() / 16, axis=1)
        partes.append(df)
    total = pd.concat(partes, ignore_index=True)
    medias = total.loc[total.grupo == "train"].groupby("etiqueta").energia.mean()
    total = total.merge(medias.rename("energia_media_train"), on="etiqueta", how="left")
    total["grupo"] = total.grupo.astype("category")
    total.to_parquet(folder / "digitos.parquet", index=False)
    return total

if __name__ == "__main__":
    preparar(Path("data"))
