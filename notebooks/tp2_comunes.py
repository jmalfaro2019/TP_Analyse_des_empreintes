"""Utilidades comunes del TP2 (biomécanique + reconocimiento de acciones).

Módulo, no notebook: el protocolo (carga, segmentación en pruebas, remuestreo,
LOSO, métricas) es idéntico en M0–M7 y no debe copiarse en cada cuaderno.

Convenios:
- Una fila de `X` = una prueba (ejecución de una actividad por un sujeto).
- `X` tiene forma (n, 200, canales): tiempo normalizado 0→1, igual que TP1.
- La duración real de cada prueba se guarda aparte porque el remuestreo la borra
  y M4/M5 la necesitan.
- Cuando se antepone "OJO:" es una trampa documentada del proyecto.
"""

import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# --- Parámetros globales (idénticos a TP1 salvo donde se indica) -------------
N_PUNTOS = 200          # longitud de la grilla temporal relativa (0→1)
SEED = 42
N_VAL = 3               # sujetos de train apartados para early stopping
BATCH, MAX_EPOCHS, PATIENCE = 256, 100, 10
G = 9.81

# Folds de desarrollo fijados de antemano (el enunciado exige no elegirlos
# después de ver los resultados). El bilan usa los 32.
FOLDS_DEV = ["S02", "S06", "S18", "S30"]

T_POSE = "Standing in T-pose"
UMBRAL_CONTACTO = 0.02  # contacto si fuerza/BW > 2 % (seuil à valider)

device = "cuda" if torch.cuda.is_available() else "cpu"

# --- Nombres de columnas ------------------------------------------------------
# OJO: "center of pressure X" también empieza por left/right; para separar
# presiones de señales usar startswith(("left pressure", "right pressure")).
COL_A = ["mass", "height", "thigh_l", "shank_l", "heel_l", "foot_l",
         "thigh_r", "shank_r", "heel_r", "foot_r"]

COL_A2 = ["mass", "height", "leg_rel", "thigh_shank_l", "thigh_shank_r",
          "foot_rel_l", "foot_rel_r", "heel_foot_l", "heel_foot_r", "asimetria_pies"]

REGIONES = [(0, 4), (4, 8), (8, 13), (13, 16)]   # talón, mediopié, antepié, dedos


# --- Carga de señales ---------------------------------------------------------
def cargar_pruebas(ruta="salidas/presion_con_eventos.csv", n_puntos=N_PUNTOS,
                   sin_tpose=True):
    """CSV etiquetado (TP1) → X (pruebas, n_puntos, 50) + metadatos por prueba."""
    columnas = pd.read_csv(ruta, sep=";", nrows=0).columns
    sensores = [c for c in columnas if c.startswith(("left ", "right "))]
    df = pd.read_csv(ruta, sep=";", dtype={c: "float32" for c in sensores})
    df = df.dropna(subset=["Name"]).reset_index(drop=True)
    if sin_tpose:
        # TP2 reconoce 30 acciones; la T-pose (2 por secuencia) queda fuera.
        df = df[df["Name"] != T_POSE].reset_index(drop=True)

    # Misma detección de pruebas que TP1: nueva prueba cuando el reloj retrocede
    # (cambio de secuencia) o salta hacia adelante (siguiente ejecución).
    df = df.sort_values(["Sujet", "Name"], kind="stable")
    salto = df.groupby(["Sujet", "Name"])["Time"].diff()
    df["prueba"] = ((salto < 0) | (salto > 0.1)).groupby(
        [df["Sujet"], df["Name"]]).cumsum()

    t_grid = np.linspace(0.0, 1.0, n_puntos)
    X, sujetos, nombres, pruebas, dur = [], [], [], [], []
    for (sujet, nombre, prueba), g in df.groupby(["Sujet", "Name", "prueba"],
                                                 sort=False):
        t = g["Time"].to_numpy(dtype="float64")
        if len(t) < 2:      # no se puede interpolar
            continue
        # Duración real (s) antes de normalizar el reloj: el remuestreo la borra.
        dur.append(t[-1] - t[0])
        t = (t - t[0]) / (t[-1] - t[0])
        res = np.empty((n_puntos, len(sensores)), dtype="float32")
        for j, canal in enumerate(sensores):
            res[:, j] = np.interp(t_grid, t, g[canal].to_numpy())
        X.append(res)
        sujetos.append(sujet)
        nombres.append(nombre)
        pruebas.append(prueba)

    clases = sorted(set(nombres))
    indice = {n: i for i, n in enumerate(clases)}
    return {
        "X": np.stack(X),
        "sensores": sensores,
        "sujetos": np.array(sujetos),
        "nombres": np.array(nombres, dtype=object),
        "prueba": np.array(pruebas, dtype="int64"),
        "dur": np.array(dur, dtype="float64"),
        "clases": clases,
        "y": np.array([indice[n] for n in nombres], dtype="int64"),
    }


# --- Antropometría -----------------------------------------------------------
def cargar_antropometria(ruta="salidas/mesures.csv"):
    """`mesures.csv` (producido en Telechargement) indexado por sujeto."""
    med = pd.read_csv(ruta, sep=";")
    if "gender" in med.columns:
        med["gender_male"] = (med["gender"].astype(str).str.lower()
                              .str.startswith(("m", "h"))).astype("float32")
    return med.set_index("Sujet")


def cargar_dataset(ruta="salidas/tp2_dataset.npz",
                   ruta_meta="salidas/tp2_dataset_meta.csv"):
    """Dataset ya preparado por TP2_Base (evita releer 1.4 GB en cada notebook)."""
    z = np.load(ruta)
    meta = pd.read_csv(ruta_meta, sep=";")
    pares = meta[["y", "Name"]].drop_duplicates().sort_values("y")
    return {
        "X": z["X"],
        "sensores": list(z["sensores"]),
        "y": z["y"],
        "prueba": z["prueba"],
        "dur": z["dur"],
        "sujetos": meta["Sujet"].to_numpy(),
        "nombres": meta["Name"].to_numpy(dtype=object),
        "clases": pares["Name"].tolist(),
    }


def tabla_anat(med, sujetos, columnas=COL_A):
    """Matriz (n_pruebas, n_variables): los valores del sujeto de cada prueba."""
    return med.loc[sujetos, columnas].to_numpy(dtype="float32")


# --- Transformaciones de canales (M3 / M4) -----------------------------------
def indices(sensores, prefijos):
    return [i for i, c in enumerate(sensores) if c.startswith(prefijos)]


def con_pooling(X, sensores):
    """Añade el promedio de cada región anatómica: (n,200,50) → (n,200,58)."""
    partes = [X]
    for prefijo in ("left pressure", "right pressure"):
        p = X[:, :, indices(sensores, prefijo)]          # (n, 200, 16)
        partes.append(np.stack([p[..., i:j].mean(-1) for i, j in REGIONES], -1))
    return np.concatenate(partes, axis=-1).astype("float32")


def fuerza_relativa(X, sensores, masa):
    """Fuerza total de cada pie dividida por el peso corporal (adimensional)."""
    jf = indices(sensores, ("left total force", "right total force"))
    return X[:, :, jf] / (masa[:, None, None] * G)       # (n, 200, 2)


def con_fisica(X, sensores, masa, umbral=UMBRAL_CONTACTO):
    """Añade 8 canales físicos normalizados: (n,200,50) → (n,200,58).

    2 fuerza/BW + 1 total + 1 balance + 2 COP + 2 contacto.
    OJO: `left total force[N]` ya viene en N (calibrada por el peso, no dividida
    por él) → se divide por mg una sola vez. El COP del README ya está en
    [-0.5, +0.5] → NO se vuelve a dividir por la longitud del pie.
    """
    f = fuerza_relativa(X, sensores, masa)
    total = f.sum(-1, keepdims=True)
    contacto = f > umbral
    balance = (f[..., :1] - f[..., 1:]) / np.clip(total, 1e-6, None)
    balance = np.where(contacto.any(-1, keepdims=True), balance, 0.0)

    jc = indices(sensores, ("left center of pressure X", "right center of pressure X"))
    cop = X[:, :, jc].copy()                       # eje longitudinal (talón→dedos)
    cop[..., :1] = np.where(contacto[..., :1], cop[..., :1], 0.0)   # pie izq.
    cop[..., 1:] = np.where(contacto[..., 1:], cop[..., 1:], 0.0)   # pie der.

    extra = np.concatenate([f, total, balance, cop, contacto.astype("float32")], -1)
    return np.concatenate([X, extra], axis=-1).astype("float32")


def tiempos_contacto(X, sensores, masa, dur, umbral=UMBRAL_CONTACTO):
    """Duración acumulada de contacto por pie (s) en la ventana."""
    contacto = fuerza_relativa(X, sensores, masa) > umbral
    dt = dur / (X.shape[1] - 1)          # ~paso medio tras el remuestreo
    return contacto.sum(1) * dt[:, None]          # (n, 2)


def t0_biomecanico(med, sujetos):
    """Escala temporal t0 = sqrt(L_miembro / g), en s."""
    leg = med.loc[sujetos, ["thigh_l", "shank_l", "thigh_r", "shank_r"]].to_numpy()
    return np.sqrt(((leg[:, :2].sum(1) + leg[:, 2:].sum(1)) / 2) / G)


# --- Ctargets biométricos (M5) ----------------------------------------------
def ctargets_bio(X, sensores, masa, umbral=UMBRAL_CONTACTO):
    """5 pseudo-cibles por ventana, calculadas desde las señales (no anotadas)."""
    f = fuerza_relativa(X, sensores, masa)
    total = f.sum(-1)
    n = (f > umbral).sum(-1)             # pies en contacto en cada frame
    return np.stack([
        total.max(1),                    # pic de fuerza total relativa
        total.mean(1),                   # fuerza media relativa
        (n == 1).mean(1),                # fracción de apoyo unipodal
        (n == 2).mean(1),                # fracción de doble apoyo
        (n == 0).mean(1),                # fracción sin carga
    ], -1).astype("float32")


# --- Protocolo LOSO ----------------------------------------------------------
def folds_loso(sujetos, seed=SEED, n_val=N_VAL, incluir=None):
    """Genera (índice, test, val, máscara_train, máscara_val, máscara_test).

    El `seed` se indexa por la posición del sujeto en la lista completa, así el
    conjunto de validación de un sujeto no cambia entre dev y bilan.
    """
    sujetos_u = sorted(set(sujetos))
    for i, s in enumerate(sujetos_u):
        if incluir is not None and s not in incluir:
            continue
        es_test = sujetos == s
        otros = [o for o in sujetos_u if o != s]
        n = min(n_val, max(1, len(otros) - 1))   # al menos 1 sujeto para train
        val = np.random.default_rng(seed + i).choice(otros, size=n, replace=False)
        es_val = np.isin(sujetos, val)
        yield i, s, val, ~es_test & ~es_val, es_val, es_test


def estandarizar(referencia, *otras):
    """Estandariza con media/desvío de `referencia` (nunca del test)."""
    if referencia.shape[1] == 0:      # sin variables anatómicas (M0, M3)
        return [x for x in (referencia,) + otras]
    mu, sd = referencia.mean(0), referencia.std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)  # columna constante: no dividir por ~0
    return [(x - mu) / sd for x in (referencia,) + otras]


# --- Modelo y entrenamiento --------------------------------------------------
class EncoderCNN(nn.Module):
    """IPS (canales × 200) → z [B, 256] con global average pooling."""

    def __init__(self, n_canales):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(n_canales, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, padding=2), nn.BatchNorm1d(128), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 256, 5, padding=2), nn.BatchNorm1d(256), nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.dim = 256

    def forward(self, x):
        return self.features(x).mean(-1)


class Red(nn.Module):
    """z = encoder(ips); logits = head([z, anatomía])."""

    def __init__(self, n_canales, n_anat, n_clases):
        super().__init__()
        self.encoder = EncoderCNN(n_canales)
        self.head = nn.Linear(self.encoder.dim + n_anat, n_clases)

    def representacion(self, x, a):
        return torch.cat([self.encoder(x), a], -1)

    def forward(self, x, a):
        return self.head(self.representacion(x, a))


class RedBio(Red):
    """Red + cabeza auxiliar que predice los 5 ctargets bio (M5)."""

    def __init__(self, n_canales, n_anat, n_clases, n_bio=5):
        super().__init__(n_canales, n_anat, n_clases)
        self.bio_head = nn.Linear(self.encoder.dim + n_anat, n_bio)

    def forward(self, x, a):
        h = self.representacion(x, a)
        return self.head(h), self.bio_head(h)


def entrenar(modelo, lote_train, lote_val, loss_fn, batch=BATCH,
             max_epochs=MAX_EPOCHS, patience=PATIENCE, seed=SEED):
    """Early stopping por loss de validación. `loss_fn(modelo, lote)` → escalar.

    `lote_*` son tuplas de tensores; el primero marca el número de muestras.
    """
    torch.manual_seed(seed)       # mismo init en cada fold → folds comparables
    modelo = modelo.to(device)
    opt = torch.optim.Adam(modelo.parameters(), lr=1e-3)
    tr = tuple(t.to(device) for t in lote_train)
    va = tuple(t.to(device) for t in lote_val)
    n = len(tr[0])
    mejor, espera, estado = np.inf, 0, None
    for _ in range(max_epochs):
        modelo.train()
        perm = torch.randperm(n, device=tr[0].device)
        for k in range(0, n, batch):
            idx = perm[k:k + batch]
            if len(idx) < 2:      # BatchNorm necesita ≥2 muestras
                continue
            opt.zero_grad()
            loss_fn(modelo, tuple(t[idx] for t in tr)).backward()
            opt.step()
        modelo.eval()
        with torch.no_grad():
            lv = loss_fn(modelo, va).item()
        if lv < mejor - 1e-4:
            mejor, espera = lv, 0
            estado = {k: v.detach().clone() for k, v in modelo.state_dict().items()}
        else:
            espera += 1
            if espera >= patience:
                break
    modelo.load_state_dict(estado)
    return modelo


@torch.no_grad()
def predecir(modelo, lote, batch=1024):
    """argmax de las clases para cada ventana (ignora salidas auxiliares)."""
    modelo.eval()
    n = len(lote[0])
    salida = []
    for k in range(0, n, batch):
        out = modelo(*(t[k:k + batch].to(device) for t in lote))
        if isinstance(out, tuple):
            out = out[0]
        salida.append(out.argmax(1).cpu())
    return torch.cat(salida).numpy()


def n_parametros(modelo):
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)


def _senales(a):
    """(n, 200, c) → tensor contiguo (n, c, 200) para Conv1d."""
    return torch.from_numpy(a.transpose(0, 2, 1).astype("float32", order="C"))


def _escalares(a):
    return torch.from_numpy(np.ascontiguousarray(a, dtype="float32"))


def correr_loso(datos, X, A, construir, loss_fn=None, loss_factory=None,
                extras=None, sujetos_test=None, etiqueta="", aux=False,
                seed=SEED, verbose=True):
    """Entrena y evalúa en LOSO con estandarización solo-train.

    X (n,200,canales) señales · A (n,k) escalares por sujeto (k puede ser 0).
    `construir(canales, k)` → modelo; `loss_fn(modelo, lote)` con
    lote = (X, A, y, *extras); `extras` son arrays (n,m) estandarizados por fold.
    Con `loss_factory(tr)` se construye una loss por fold (M6, cuyo μ/σ depende
    del train). `aux=True` mide el error de la cabeza auxiliar en test (M5).
    Devuelve predicciones, métricas globales y accuracy por sujeto.
    """
    y, sujetos = datos["y"], datos["sujetos"]
    extras = extras or []
    sujetos_test = sujetos_test if sujetos_test is not None else sorted(set(sujetos))
    pred = np.full(len(y), -1, dtype="int64")
    mse_aux = np.full(len(y), np.nan)
    acc_fold, params = {}, None
    inicio = time.time()

    for i, s, val, tr, va, te in folds_loso(sujetos, seed, N_VAL, sujetos_test):
        Xtr, Xva, Xte = estandarizar(X[tr], X[va], X[te])
        Atr, Ava, Ate = estandarizar(A[tr], A[va], A[te])

        lote_tr = [_senales(Xtr), _escalares(Atr), torch.from_numpy(y[tr])]
        lote_va = [_senales(Xva), _escalares(Ava), torch.from_numpy(y[va])]
        for e in extras:      # p. ej. pseudo-cibles bio de M5
            etr, eva, ete = estandarizar(e[tr], e[va], e[te])
            lote_tr.append(_escalares(etr))
            lote_va.append(_escalares(eva))

        modelo = construir(X.shape[2], A.shape[1])
        params = n_parametros(modelo)
        funcion = loss_factory(tr) if loss_factory is not None else loss_fn
        modelo = entrenar(modelo, lote_tr, lote_va, funcion, seed=seed)
        pred[te] = predecir(modelo, [_senales(Xte), _escalares(Ate)])

        if aux and extras:            # error de la cabeza auxiliar (cabeza 2)
            modelo.eval()
            with torch.no_grad():
                _, bio_pred = modelo(_senales(Xte), _escalares(Ate))
            mse_aux[te] = ((bio_pred.cpu().numpy() - ete) ** 2).mean(1)

        acc_fold[s] = (pred[te] == y[te]).mean()
        if verbose:
            hechos = len(acc_fold)
            print(f"  {etiqueta} fold {hechos:02d}/{len(sujetos_test)}  test={s}  "
                  f"val={sorted(val)}  acc={acc_fold[s]:.4f}")

    m = np.isin(sujetos, sujetos_test)
    assert (pred[m] >= 0).all(), "algún fold no dejó predicciones"
    return {
        "etiqueta": etiqueta,
        "pred": pred,
        "mascara": m,
        "acc_fold": pd.Series(acc_fold),
        "mse_aux": pd.Series(mse_aux[m]),
        "params": params,
        "minutos": (time.time() - inicio) / 60,
        **metricas(y[m], pred[m], len(datos["clases"]), sujetos[m]),
    }


def fila_resumen(res):
    """Fila de tabla comparativa: macro F1 ± desvío entre sujetos y parámetros."""
    return {
        "Modelo": res["etiqueta"],
        "acc": res["acc"],
        "macro_f1": res["macro_f1"],
        "acc_por_sujeto": res["acc_fold"].mean(),
        "sd_por_sujeto": res["acc_fold"].std(),
        "params": res["params"],
        "min": res["minutos"],
    }


# --- Pérdidas del TP2 --------------------------------------------------------
def perdida_aux(lam=0.1):
    """M5: CE + lam · MSE contra los 5 ctargets bio (lote = X, A, y, bio)."""
    def loss(modelo, lote):
        logits, bio_pred = modelo(lote[0], lote[1])
        return (F.cross_entropy(logits, lote[2])
                + lam * F.mse_loss(bio_pred, lote[3]))
    return loss


def fabrica_perdida_compat(bio, y, n_clases, lam=0.05, floor=0.25):
    """M6: CE + lam · E_p[d], distancia estandarizada a la firma de cada clase.

    μ_k y σ_k se recalculan en cada fold con `fabrica(tr)` usando solo el train
    (y el mismo estandarizado que reciben las pseudo-cibles).
    """
    def fabrica(tr):
        mu_b, sd_b = bio[tr].mean(0), bio[tr].std(0) + 1e-8
        bz = (bio - mu_b) / sd_b
        mu = np.stack([bz[tr & (y == k)].mean(0) for k in range(n_clases)])
        sg = np.stack([bz[tr & (y == k)].std(0) for k in range(n_clases)])
        mu_t = torch.from_numpy(mu.astype("float32")).to(device)
        sg_t = torch.from_numpy(np.maximum(sg, floor).astype("float32")).to(device)

        def loss(modelo, lote):
            logits = modelo(lote[0], lote[1])
            d = ((lote[3][:, None, :] - mu_t) / sg_t).square().mean(-1)
            return (F.cross_entropy(logits, lote[2])
                    + lam * (logits.softmax(-1) * d).sum(-1).mean())
        return loss
    return fabrica



# --- Métricas ----------------------------------------------------------------
def metricas(y, pred, n_clases, sujetos):
    """accuracy, macro F1, recall por clase, accuracy por sujeto y confusión."""
    cm = np.zeros((n_clases, n_clases), dtype="int64")
    np.add.at(cm, (y, pred), 1)
    tp = cm.diagonal()
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    f1 = 2 * tp / np.clip(2 * tp + fp + fn, 1, None)
    presente = cm.sum(1) > 0
    return {
        "acc": float((pred == y).mean()),
        "macro_f1": float(f1[presente].mean()),
        "f1": f1,
        "recall": cm.diagonal() / np.clip(cm.sum(1), 1, None),
        "cm": cm,
        "acc_sujeto": pd.Series(pred == y).groupby(sujetos).mean(),
    }
