"""Entrena, selecciona por validación y exporta las capas densas a TF.js."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from src.modelos.arquitectura import Lector

def tensores(df: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
    """Convierte una partición en imágenes (N,64) y clases (N,)."""
    return (torch.tensor(df.iloc[:, :64].to_numpy(dtype="float32") / 16),
            torch.tensor(df.etiqueta.to_numpy(dtype="int64")))

def exportar(model: Lector, destino: Path) -> None:
    """Transpone pesos PyTorch (out,in) para tf.matMul (in,out)."""
    capas = [{"w": capa.weight.detach().T.tolist(), "b": capa.bias.detach().tolist()}
             for capa in model.capas if isinstance(capa, nn.Linear)]
    destino.write_text(json.dumps(capas, separators=(",", ":")))

def entrenar(folder: Path, web: Path, epochs: int = 65) -> None:
    """Reserva validación, guarda el mejor estado y evalúa una vez en test."""
    torch.manual_seed(42)
    torch.set_num_threads(1)
    df = pd.read_parquet(folder / "digitos.parquet")
    train = df.loc[df.grupo == "train"]
    val = train.sample(frac=.15, random_state=42)
    x, y = tensores(train.drop(val.index))
    vx, vy = tensores(val)
    loader = DataLoader(TensorDataset(x, y), batch_size=64, shuffle=True)
    model = Lector()
    optim = torch.optim.AdamW(model.parameters(), lr=.002)
    loss = nn.CrossEntropyLoss()
    mejor = float("inf")
    history = []
    for epoch in range(epochs):
        model.train()
        suma = 0.
        for batch, labels in loader:
            optim.zero_grad()
            coste = loss(model(batch), labels)
            coste.backward()
            optim.step()
            suma += coste.item() * len(batch)
        model.eval()
        with torch.no_grad():
            validacion = loss(model(vx), vy).item()
        history.append([suma / len(x), validacion])
        if validacion < mejor:
            mejor = validacion
            torch.save(model.state_dict(), folder / "lector.pt")
            best_epoch = epoch + 1
    model.load_state_dict(torch.load(folder / "lector.pt", weights_only=True))
    tx, ty = tensores(df.loc[df.grupo == "test"])
    with torch.no_grad():
        aciertos = (model(tx).argmax(1) == ty).sum().item()
    web.mkdir(parents=True, exist_ok=True)
    exportar(model, web / "pesos.json")
    ejemplos = [tx[np.flatnonzero(ty.numpy() == i)[0]].tolist() for i in range(10)]
    (web / "evaluacion.json").write_text(json.dumps(dict(historia=history, epoca=best_epoch,
        aciertos=aciertos, total=len(ty), ejemplos=ejemplos)))

if __name__ == "__main__":
    entrenar(Path("data"), Path("web/modelo"))
