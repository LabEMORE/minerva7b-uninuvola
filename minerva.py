"""Minerva 7B (Minerva-7B-instruct-v1.0) a precisione piena, tutto sulla GPU.

Se i pesi mancano, vengono scaricati al primo uso nello spazio personale.

Uso da notebook:   from minerva import Minerva; m = Minerva(); print(m.chiedi("Ciao!"))
Uso da terminale:  minerva "La tua domanda"
"""
import json, os, shutil, sys, time, torch
from concurrent.futures import ThreadPoolExecutor
from transformers import AutoTokenizer, AutoModelForCausalLM

MODELLO = "sapienzanlp/Minerva-7B-instruct-v1.0"
REVISIONE = "d1fc0f0e589ae879c5ac763e0e4206a4d14a3f6d"
CARTELLA = "model-7b"
GB = 15  # da scaricare


def completo(cartella):
    """Vero se ci sono tutti i file dei pesi, non solo una parte."""
    try:
        with open(os.path.join(cartella, "model.safetensors.index.json")) as f:
            file = set(json.load(f)["weight_map"].values())
    except OSError:
        return False
    return all(os.path.isfile(os.path.join(cartella, n)) for n in file | {"config.json", "tokenizer.json"})


def scarica():
    """Scarica i pesi nello spazio personale. Se si interrompe, rilanciandola riprende."""
    from huggingface_hub import snapshot_download
    dest = os.path.expanduser(f"~/minerva/{CARTELLA}")
    os.makedirs(dest, exist_ok=True)
    fatti = sum(os.lstat(os.path.join(d, n)).st_blocks * 512 for d, _, file in os.walk(dest) for n in file)
    servono = (GB + 2) * 1e9 - fatti
    liberi = shutil.disk_usage(dest).free
    if not completo(dest) and liberi < servono:
        raise RuntimeError(f"Spazio insufficiente in {dest}: servono altri {servono / 1e9:.0f} GB, "
                           f"liberi {liberi / 1e9:.0f} GB.")
    print(f"Scarico i pesi di Minerva 7B ({GB} GB) in {dest}: succede solo la prima volta. "
          "Se si interrompe, ripeti il comando e riprende.", file=sys.stderr, flush=True)
    snapshot_download(MODELLO, revision=REVISIONE, local_dir=dest)
    return dest


def trova_pesi():
    scelta = os.environ.get("MINERVA_MODEL")
    if scelta:
        if not completo(scelta):
            raise FileNotFoundError(f"MINERVA_MODEL indica {scelta}, dove i pesi mancano o sono incompleti.")
        return scelta
    for base in ("/home/jovyan/uniapps/minerva", os.path.expanduser("~/minerva")):  # comune, poi personale
        if completo(os.path.join(base, CARTELLA)):
            return os.path.join(base, CARTELLA)
    return scarica()


def preleggi(cartella, blocco=16 * 2**20):
    """Porta i pesi in memoria con letture parallele: molto più veloce che leggerli a richiesta."""
    def leggi(voce):
        with open(voce[0], "rb", buffering=0) as f:
            os.preadv(f.fileno(), [bytearray(blocco)], voce[1])
    file = [os.path.join(cartella, n) for n in sorted(os.listdir(cartella)) if n.endswith(".safetensors")]
    with ThreadPoolExecutor(16) as gruppo:
        list(gruppo.map(leggi, [(f, i) for f in file for i in range(0, os.path.getsize(f), blocco)]))


class Minerva:
    def __init__(self, gpu_gib=19.0, thread=16):
        if not torch.cuda.is_available():
            raise RuntimeError("GPU non trovata: riavvia il server scegliendo 1 GPU.")
        percorso = trova_pesi()
        torch.set_num_threads(thread)
        preleggi(percorso)
        self.tok = AutoTokenizer.from_pretrained(percorso)
        self.model = AutoModelForCausalLM.from_pretrained(percorso, dtype=torch.bfloat16)
        self.model.eval()
        self.contesto = self.model.config.max_position_embeddings
        base = self.model.model
        for modulo in (base.embed_tokens, base.norm, base.rotary_emb, self.model.lm_head):
            modulo.to("cuda")
        for strato in base.layers:
            for nome, figlio in strato.named_children():
                if nome != "mlp":
                    figlio.to("cuda")
        self.su_gpu = 0
        for strato in base.layers:
            peso = sum(p.numel() * p.element_size() for p in strato.mlp.parameters())
            if torch.cuda.memory_allocated() + peso < gpu_gib * 2**30:
                strato.mlp.to("cuda")
                self.su_gpu += 1
            else:
                strato.mlp.register_forward_pre_hook(lambda _, a: tuple(t.to("cpu") for t in a))
                strato.mlp.register_forward_hook(
                    lambda _, a, u: tuple(t.to("cuda") if torch.is_tensor(t) else t for t in u)
                    if isinstance(u, tuple) else u.to("cuda"))
        self.su_cpu = len(base.layers) - self.su_gpu

    @torch.inference_mode()
    def chiedi(self, domanda, sistema=None, max_token=400, storia=None, **opzioni):
        messaggi = ([{"role": "system", "content": sistema}] if sistema else []) + list(storia or [])
        messaggi.append({"role": "user", "content": domanda})
        x = self.tok.apply_chat_template(messaggi, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids, mask = x["input_ids"].to("cuda"), x["attention_mask"].to("cuda")
        if ids.shape[1] + max_token > self.contesto:
            raise ValueError(f"Testo troppo lungo: {ids.shape[1]} token più {max_token} di risposta, "
                             f"il massimo è {self.contesto}.")
        opzioni.setdefault("do_sample", False)
        opzioni.setdefault("use_cache", True)  # la configurazione del modello la disattiva, e sarebbe molto più lento
        t = time.time()
        y = self.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_token, **opzioni)
        nuovi = y[0, ids.shape[1]:]
        self.velocita = len(nuovi) / (time.time() - t)
        return self.tok.decode(nuovi, skip_special_tokens=True).strip()


if __name__ == "__main__":
    domande = sys.argv[1:]
    if domande == ["--scarica"]:
        print("Pesi pronti in", scarica())
        sys.exit()
    t = time.time()
    m = Minerva()
    print(f"Minerva 7B pronta in {time.time() - t:.0f} s; strati su GPU: {m.su_gpu}, "
          f"in parte su CPU: {m.su_cpu}", flush=True)
    prova = not domande
    domande = domande or [
        "Chi ha scritto I promessi sposi e in quale periodo storico sono ambientati? Rispondi in due frasi.",
        "Che emozione esprime questa frase? 'Non ci posso credere, ce l'abbiamo fatta!' Rispondi con una parola e una breve spiegazione.",
    ]
    for d in domande:
        print(f"\nD: {d}\nR: {m.chiedi(d, max_token=150 if prova else 400)}")
        print(f"[{m.velocita:.1f} token/s, GPU max {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB]", flush=True)
    if prova:
        print("PROVA_OK")
