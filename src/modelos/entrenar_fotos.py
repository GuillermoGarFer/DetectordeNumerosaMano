"""Ajuste supervisado para filas numéricas, con prueba por imagen completa."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from src.modelos.arquitectura import Lector
from src.modelos.entrenamiento import exportar

DATA = Path("data/handwritten_numbers_v1")
DEST = Path("web/modelo-fotos")


def segmentos(path: Path) -> list[np.ndarray]:
    """Encuadra la foto en 800 × 280 y reproduce el muestreo del navegador."""
    with Image.open(path) as image:
        gray = image.convert("L")
        scale = min(800 / gray.width, 280 / gray.height)
        raw = np.asarray(gray.resize((round(gray.width * scale), round(gray.height * scale)),
                                     Image.Resampling.BILINEAR))
    mask = raw < 150
    columns = mask.any(axis=0)
    edges = np.flatnonzero(np.diff(columns, prepend=False, append=False))
    result = []
    for left, end in edges.reshape(-1, 2):
        rows = np.flatnonzero(mask[:, left:end].any(axis=1))
        if rows[-1] - rows[0] < 2:
            continue
        ink = 1 - raw[rows[0]:rows[-1]+1, left:end].astype(float) / 255
        h, w = ink.shape
        scale = min(7/w, 8/h)
        y, x = np.indices((h, w))
        col = ((8-w*scale)/2+(x+.5)*scale).astype(int).clip(0,7)
        row = ((8-h*scale)/2+(y+.5)*scale).astype(int).clip(0,7)
        sums = np.bincount((8*row+col).ravel(), ink.ravel()*scale**2, minlength=64)
        result.append(sums.clip(0,1).astype("float32"))
    return result


def pares(records: list) -> tuple[Tensor, Tensor]:
    """Empareja posiciones solo si coincide la longitud anotada."""
    items = [(x,int(d)) for xs,code in records if len(xs)==len(code)
             for x,d in zip(xs,code)]
    return torch.tensor(np.stack([x for x,_ in items])), torch.tensor([d for _,d in items])


@torch.no_grad()
def aciertos(model: Lector, records: list) -> int:
    """Cuenta códigos exactos; un fallo de segmentación cuenta como error."""
    total = 0
    for xs,code in records:
        if len(xs)==len(code):
            pred = model(torch.tensor(np.stack(xs))).argmax(1).tolist()
            total += "".join(map(str,pred)) == code
    return total


def main() -> None:
    """Separa por contenido antes del ajuste y selecciona por validación."""
    labels = (DATA/"labels.csv").read_text().strip().split(",")
    groups: list[list] = [[],[],[]]
    for i, label in enumerate(labels):
        path = DATA/f"{i}.png"
        if not label.isascii() or not label.isdigit():
            raise ValueError(f"Etiqueta no numérica: {i}")
        bucket = int(hashlib.sha256(path.read_bytes()).hexdigest()[:8],16)%100
        groups[0 if bucket<70 else 1 if bucket<85 else 2].append((segmentos(path),label))
    train,val,test = groups
    torch.manual_seed(42)
    torch.set_num_threads(1)
    model = Lector()
    model.load_state_dict(torch.load("data/lector.pt",weights_only=True))
    model.eval()
    baseline = aciertos(model,test)
    x,y = pares(train)
    vx,vy = pares(val)
    loader = DataLoader(TensorDataset(x,y),batch_size=64,shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0005)
    loss = nn.CrossEntropyLoss()
    history = []
    best = float("inf")
    for epoch in range(25):
        model.train()
        suma = 0.
        for batch,labels_batch in loader:
            optimizer.zero_grad()
            value = loss(model(batch),labels_batch)
            value.backward()
            optimizer.step()
            suma += value.item()*len(batch)
        model.eval()
        with torch.no_grad():
            validation = loss(model(vx),vy).item()
        history.append([suma/len(x),validation])
        if validation<best:
            best = validation
            best_epoch = epoch+1
            torch.save(model.state_dict(),"data/lector-fotos.pt")
    model.load_state_dict(torch.load("data/lector-fotos.pt",weights_only=True))
    result = dict(aciertos=aciertos(model,test),total=len(test),base=baseline,
                  particiones=list(map(len,groups)),cifras_entrenadas=len(x),
                  filas_entrenadas=sum(len(xs)==len(code) for xs,code in train),
                  epoca=best_epoch)
    print(result)
    DEST.mkdir(exist_ok=True)
    exportar(model,DEST/"pesos.json")
    examples=json.loads(Path("web/modelo/evaluacion.json").read_text())["ejemplos"]
    (DEST/"evaluacion.json").write_text(json.dumps(dict(**result,historia=history,ejemplos=examples)))


if __name__ == "__main__":
    main()
