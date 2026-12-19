#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
 MiniGPT  |  Sıfırdan yazılmış, uçtan uca Transformer (decoder-only) Dil Modeli
==============================================================================

Tek dosyada 4 ana bileşen:

  1) TOKENIZER & DATA PIPELINE
     - Hugging Face `tokenizers` ile SIFIRDAN eğitilen byte-level BPE tokenizer
     - Metin temizleme (unicode normalizasyonu, HTML/URL temizliği, tekrar eleme)
     - Dokümanları <eos> ile birleştirip (packing) sabit uzunluklu bloklara bölme
     - pin_memory + non_blocking ile GPU'ya hızlı besleme (DataLoader)

  2) TRANSFORMER MİMARİSİ (GPT tarzı)
     - Token Embedding + Positional Encoding (sinusoidal | learned | RoPE)
     - Multi-Head Causal Self-Attention (manuel + Flash/SDPA yolu + KV-cache)
     - Feed-Forward (GELU) katmanları, Pre-LayerNorm, residual bağlantılar
     - Weight tying, GPT-2 tarzı ağırlık başlatma

  3) EĞİTİM & OPTİMİZASYON
     - AdamW (weight-decay gruplu), warmup + cosine LR scheduler
     - Cross-entropy loss, backpropagation, gradient clipping, gradient accumulation
     - Mixed precision (bf16/fp16), opsiyonel torch.compile
     - Overfitting önleme: dropout, weight decay, validation, early stopping,
       en iyi checkpoint'i geri yükleme
     - Checkpoint / resume

  4) INFERENCE & GENERATION
     - temperature, top-k, top-p, repetition penalty
     - KV-cache ile hızlı üretim, streaming çıktı, etkileşimli mod

KURULUM
    pip install torch tokenizers
    pip install datasets safetensors transformers      # opsiyonel

KULLANIM
    # 0) Mimari testleri (saniyeler sürer, GPU gerekmez)
    python transformer_llm.py selftest

    # 1) Demo eğitim (veri vermezseniz yerleşik Türkçe sentetik korpus kullanılır)
    python transformer_llm.py train --preset tiny

    # 2) Kendi verinizle (.txt / .md / .jsonl dosyası veya klasörü)
    python transformer_llm.py train --data_path veri_klasoru/ --preset small --vocab_size 16000

    # 3) Hugging Face veri setiyle
    python transformer_llm.py train --hf_dataset roneneldan/TinyStories --max_docs 200000 --preset small

    # 4) Metin üret
    python transformer_llm.py generate --out_dir runs/minigpt --prompt "Bu sabah" --temperature 0.8 --top_k 40

    # 5) Etkileşimli mod
    python transformer_llm.py chat --out_dir runs/minigpt
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import inspect
import json
import logging
import math
import os
import random
import re
import sys
import time
import unicodedata
from array import array
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable, Iterator, List, NamedTuple, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset

try:
    from nexus_architecture import ChatOrchestrator
except ImportError:
    ChatOrchestrator = None


try:
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Gerekli kütüphane eksik. Kurulum:  pip install tokenizers") from exc

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("minigpt")


# =============================================================================
# 0) GENEL YARDIMCILAR
# =============================================================================
def set_seed(seed: int) -> None:
    """Tekrarlanabilirlik için tüm rastgelelik kaynaklarını sabitler."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name: str = "auto") -> torch.device:
    """'auto' -> CUDA varsa CUDA, Apple Silicon'da MPS, yoksa CPU."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_amp_dtype(device: torch.device, name: str = "auto") -> Optional[torch.dtype]:
    """Mixed-precision dtype seçer. Dönen None -> AMP kapalı (saf float32)."""
    name = name.lower()
    if name in ("float32", "fp32", "none"):
        return None
    if name in ("bfloat16", "bf16"):
        dtype = torch.bfloat16
    elif name in ("float16", "fp16"):
        dtype = torch.float16
    elif name == "auto":
        if device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return None
    else:
        raise ValueError(f"Bilinmeyen dtype: {name!r} (auto|float32|bfloat16|float16)")
    if device.type == "cuda" or (device.type == "cpu" and dtype == torch.bfloat16):
        return dtype
    log.warning("%s üzerinde %s autocast desteklenmiyor -> float32 kullanılacak", device.type, dtype)
    return None


def autocast_ctx(device: torch.device, amp_dtype: Optional[torch.dtype]):
    """Mixed-precision bağlamı (AMP kapalıysa hiçbir şey yapmayan context)."""
    if amp_dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=amp_dtype)


def make_grad_scaler(enabled: bool):
    """fp16 eğitimde gradient underflow'u önleyen GradScaler (bf16/fp32'de pasif)."""
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # eski torch sürümleri
        return torch.cuda.amp.GradScaler(enabled=enabled)


def atomic_save(obj, path: Path) -> None:
    """Önce geçici dosyaya yazıp sonra yer değiştirir -> yarım kalan checkpoint oluşmaz."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def safe_torch_load(path: Path):
    """Checkpoint'i güvenli şekilde (mümkünse weights_only=True) yükler."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # weights_only parametresini bilmeyen eski torch
        return torch.load(path, map_location="cpu")


# =============================================================================
# 1) KONFİGÜRASYONLAR
# =============================================================================
@dataclass
class ModelConfig:
    """Transformer mimarisinin tüm hiperparametreleri."""

    vocab_size: int = 8000
    block_size: int = 256            # maksimum bağlam (context) uzunluğu
    n_layer: int = 6                 # Transformer blok sayısı
    n_head: int = 6                  # attention head sayısı
    n_embd: int = 384                # gömme (embedding) boyutu
    ffn_mult: int = 4                # feed-forward gizli boyut çarpanı
    dropout: float = 0.1             # overfitting'e karşı regularizasyon
    bias: bool = True                # Linear/LayerNorm bias kullan
    pos_encoding: str = "sinusoidal"  # "sinusoidal" | "learned" | "rope"
    rope_theta: float = 10000.0
    tie_weights: bool = True         # embedding ve çıkış katmanı ağırlık paylaşımı
    use_flash: bool = True           # F.scaled_dot_product_attention kullan
    gradient_checkpointing: bool = False  # VRAM tasarrufu (daha yavaş)

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(f"n_embd ({self.n_embd}), n_head ({self.n_head}) değerine tam bölünmeli")
        if self.n_embd % 2 != 0:
            raise ValueError("n_embd çift sayı olmalı")
        if self.pos_encoding not in ("sinusoidal", "learned", "rope"):
            raise ValueError("pos_encoding: 'sinusoidal' | 'learned' | 'rope' olmalı")
        if self.pos_encoding == "rope" and (self.n_embd // self.n_head) % 2 != 0:
            raise ValueError("RoPE için head_dim (n_embd / n_head) çift olmalı")


@dataclass
class DataConfig:
    """Veri kaynağı, temizleme, tokenizer ve DataLoader ayarları."""

    data_path: Optional[str] = None      # .txt/.md/.jsonl dosyası veya klasörü
    hf_dataset: Optional[str] = None     # örn. "roneneldan/TinyStories"
    hf_config: Optional[str] = None
    hf_split: str = "train"
    hf_text_column: str = "text"
    max_docs: Optional[int] = None
    doc_split: str = "paragraph"         # paragraph | line | file (dosyadan doküman çıkarma biçimi)
    demo_docs: int = 3000                # veri verilmezse üretilecek sentetik doküman sayısı
    min_chars: int = 20
    dedupe: bool = True
    val_fraction: float = 0.05
    vocab_size: int = 8000
    min_frequency: int = 2
    stride: Optional[int] = None         # None -> block_size (örtüşmesiz bloklar)
    batch_size: int = 32
    num_workers: int = 0


@dataclass
class TrainConfig:
    """Optimizasyon ve eğitim döngüsü ayarları."""

    out_dir: str = "runs/minigpt"
    max_steps: int = 2000
    grad_accum_steps: int = 1
    lr: float = 6e-4
    min_lr_ratio: float = 0.1            # cosine sonunda lr = lr * min_lr_ratio
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_steps: int = 100
    eval_interval: int = 100
    eval_iters: int = 50
    log_interval: int = 10
    patience: int = 8                    # early stopping: kaç değerlendirme iyileşme olmazsa dur (0=kapalı)
    min_delta: float = 0.0
    dtype: str = "auto"                  # auto | float32 | bfloat16 | float16
    compile: bool = False
    seed: int = 1337
    device: str = "auto"
    sample_prompt: Optional[str] = None  # her değerlendirmede örnek metin üret


@dataclass
class GenerationConfig:
    """Metin üretimi (inference) ayarları."""

    max_new_tokens: int = 120
    temperature: float = 0.8             # 0 -> greedy
    top_k: Optional[int] = 50            # None/0 -> kapalı
    top_p: Optional[float] = 0.95        # None/1.0 -> kapalı
    repetition_penalty: float = 1.0      # >1 tekrarı cezalandırır
    stop_at_eos: bool = True
    use_cache: bool = True               # KV-cache
    seed: Optional[int] = None


# Hazır boyut ayarları (CLI argümanları bunları ezebilir)
PRESETS = {
    # ~1M parametre -> CPU'da dakikalar içinde demo
    "tiny": dict(n_layer=4, n_head=4, n_embd=128, block_size=128, dropout=0.1,
                 batch_size=32, grad_accum_steps=1, lr=1e-3, warmup_steps=50,
                 max_steps=800, eval_interval=100, eval_iters=20),
    # ~12M parametre -> tek GPU'da hızlı deney
    "small": dict(n_layer=6, n_head=6, n_embd=384, block_size=256, dropout=0.1,
                  batch_size=32, grad_accum_steps=1, lr=6e-4, warmup_steps=200,
                  max_steps=10000, eval_interval=250, eval_iters=50),
    # ~110M parametre (GPT-2 small boyutu) -> ciddi GPU + büyük veri gerekir
    "base": dict(n_layer=12, n_head=12, n_embd=768, block_size=1024, dropout=0.1,
                 batch_size=8, grad_accum_steps=8, lr=3e-4, warmup_steps=1000,
                 max_steps=100000, eval_interval=1000, eval_iters=100),
}


# =============================================================================
# 2) METİN TEMİZLEME
# =============================================================================
class TextCleaner:
    """Ham metni modele girmeden önce temizler.

    Yapılanlar: unicode NFC normalizasyonu, kontrol karakterleri, HTML etiketleri,
    URL'ler, fazla boşluk/satır, çok kısa dokümanları eleme.
    """

    _URL = re.compile(r"https?://\S+|www\.\S+")
    _HTML = re.compile(r"</?[A-Za-z][^>]*>")
    _CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
    _ZERO_WIDTH = re.compile(r"[\u200b\ufeff]")
    _SPACES = re.compile(r"[ \t\u00a0]+")
    _BLANKS = re.compile(r"\n{3,}")

    def __init__(self, strip_urls: bool = True, strip_html: bool = True, min_chars: int = 20) -> None:
        self.strip_urls = strip_urls
        self.strip_html = strip_html
        self.min_chars = min_chars

    def clean(self, text: object) -> Optional[str]:
        """Temiz metni döndürür; doküman çok kısa/boşsa None."""
        if not isinstance(text, str):
            return None
        text = unicodedata.normalize("NFC", text)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = self._CTRL.sub("", text)
        text = self._ZERO_WIDTH.sub("", text)
        if self.strip_html:
            text = self._HTML.sub(" ", text)
        if self.strip_urls:
            text = self._URL.sub(" ", text)
        text = self._SPACES.sub(" ", text)
        text = "\n".join(line.strip() for line in text.split("\n"))
        text = self._BLANKS.sub("\n\n", text).strip()
        return text if len(text) >= self.min_chars else None


# =============================================================================
# 3) TOKENIZER (Hugging Face `tokenizers` ile sıfırdan byte-level BPE)
# =============================================================================
SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]


class BPETokenizer:
    """Byte-level BPE tokenizer sarmalayıcısı.

    Byte-level olduğu için hiçbir karakter "bilinmeyen" olmaz (Türkçe harfler, emoji vb. dahil).
    Eğitilen tokenizer `tokenizer.json` olarak kaydedilir ve Hugging Face ile uyumludur.
    """

    def __init__(self, tok: Tokenizer) -> None:
        self.tok = tok
        self.pad_id = tok.token_to_id("<pad>")
        self.unk_id = tok.token_to_id("<unk>")
        self.bos_id = tok.token_to_id("<bos>")
        self.eos_id = tok.token_to_id("<eos>")

    # ---- eğitim / yükleme / kaydetme ------------------------------------------------
    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int, min_frequency: int = 2,
              show_progress: bool = True) -> "BPETokenizer":
        """Verilen metinlerden SIFIRDAN BPE sözlüğü öğrenir."""
        tok = Tokenizer(models.BPE(unk_token="<unk>"))
        tok.normalizer = normalizers.NFC()
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=show_progress,
        )
        tok.train_from_iterator(texts, trainer=trainer)
        return cls(tok)

    @classmethod
    def load(cls, path: Path) -> "BPETokenizer":
        return cls(Tokenizer.from_file(str(path)))

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.tok.save(str(path))

    def export_hf(self, out_dir: Path) -> bool:
        """(Opsiyonel) `transformers.AutoTokenizer.from_pretrained(out_dir)` ile yüklenebilen format."""
        try:
            from transformers import PreTrainedTokenizerFast

            fast = PreTrainedTokenizerFast(
                tokenizer_object=self.tok,
                unk_token="<unk>", pad_token="<pad>", bos_token="<bos>", eos_token="<eos>",
            )
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            fast.save_pretrained(str(out_dir))
            return True
        except Exception as exc:  # transformers yok veya sürüm uyumsuz -> kritik değil
            log.info("HF tokenizer export atlandı (%s)", type(exc).__name__)
            return False

    # ---- kodlama / çözme ------------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        return self.tok.get_vocab_size()

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids = self.tok.encode(text).ids
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def encode_batch(self, texts: Sequence[str]) -> List[List[int]]:
        """Rust tarafında paralel kodlama (çok hızlı)."""
        return [e.ids for e in self.tok.encode_batch(list(texts))]

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=skip_special)


# =============================================================================
# 4) KORPUS KAYNAKLARI (dosya / Hugging Face datasets / yerleşik demo)
# =============================================================================
def _iter_text_files(path: Path) -> Iterator[Path]:
    if path.is_file():
        yield path
        return
    for p in sorted(path.rglob("*")):
        if p.is_file() and p.suffix.lower() in {".txt", ".md", ".jsonl"}:
            yield p


def iter_documents_from_path(path: str, doc_split: str = "paragraph", max_docs: Optional[int] = None) -> Iterator[str]:
    """Dosya/klasörden doküman üretir; TXT/MD/JSONL yanında Parquet destekler."""
    root = Path(path)
    if not root.exists():
        raise SystemExit(f"Veri yolu bulunamadı: {path}")
    if root.is_file() and root.suffix.lower() == ".parquet":
        # Yerel Parquet dosyasını doğrudan PyArrow ile oku. Böylece
        # datasets.load_dataset("parquet", ...) çağrısının uzak HF builder
        # aramasına düşmesi ve parquet.py için 404 üretmesi engellenir.
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise SystemExit("Parquet okumak için: pip install pyarrow") from exc
        try:
            parquet_file = pq.ParquetFile(str(root))
            count = 0
            for batch in parquet_file.iter_batches(batch_size=128):
                for row in batch.to_pylist():
                    if max_docs is not None and max_docs > 0 and count >= max_docs:
                        return
                    text = _instruction_row_to_text(row, "auto")
                    if text:
                        yield text
                        count += 1
        except Exception as exc:
            raise SystemExit(f"Parquet dosyası okunamadı ({root}): {exc}") from exc
        return
    for fp in _iter_text_files(root):
        if fp.suffix.lower() == ".jsonl":
            with fp.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict) and isinstance(obj.get("text"), str):
                        yield obj["text"]
            continue
        raw = fp.read_text(encoding="utf-8", errors="replace")
        if doc_split == "file":
            yield raw
        elif doc_split == "line":
            for line in raw.split("\n"):
                if line.strip():
                    yield line
        else:  # paragraph: boş satırla ayrılmış bloklar
            yield from re.split(r"\n\s*\n", raw)


def _instruction_row_to_text(row: dict, preferred_column: str = "auto") -> Optional[str]:
    """OpenOrca-tr ve genel instruction dataset satırlarını sohbet metnine dönüştürür."""
    if not isinstance(row, dict):
        return None
    if preferred_column and preferred_column != "auto":
        value = row.get(preferred_column)
        if isinstance(value, str) and value.strip():
            return value.strip()
    system = row.get("system_prompt-turkish") or row.get("system_prompt") or row.get("system")
    question = row.get("question-turkish") or row.get("question") or row.get("instruction") or row.get("prompt")
    answer = row.get("response-turkish") or row.get("response") or row.get("output") or row.get("answer")
    if not question and not answer:
        for key in ("text", "content", "conversation"):
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    parts = []
    if isinstance(system, str) and system.strip():
        parts.append("Sistem: " + system.strip())
    if isinstance(question, str) and question.strip():
        parts.append("Kullanıcı: " + question.strip())
    if isinstance(answer, str) and answer.strip():
        parts.append("Asistan: " + answer.strip())
    return "\n".join(parts) if len(parts) >= 2 else (parts[0] if parts else None)


def iter_hf_dataset(cfg: DataConfig) -> Iterator[str]:
    """Hugging Face dataset akışı; OpenOrca-tr'nin Türkçe kolonlarını otomatik tanır."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Hugging Face veri setleri için: pip install datasets") from exc
    streaming = cfg.max_docs is not None and cfg.max_docs > 0
    ds = load_dataset(cfg.hf_dataset, cfg.hf_config, split=cfg.hf_split, streaming=streaming)
    for i, row in enumerate(ds):
        if cfg.max_docs is not None and cfg.max_docs > 0 and i >= cfg.max_docs:
            break
        text = _instruction_row_to_text(row, cfg.hf_text_column)
        if text:
            yield text


# ---- Yerleşik demo korpus: dış veri olmadan uçtan uca çalıştırmak için ---------------
_DEMO_NAMES = ["Ali", "Ayşe", "Mehmet", "Zeynep", "Can", "Elif", "Burak", "Selin", "Kerem", "Deniz", "Ece", "Emre"]
_DEMO_TIMES = ["Bu sabah", "Dün akşam", "Hafta sonu", "Bugün", "Geçen cumartesi", "Tatilin ilk günü"]
_DEMO_WEATHER = [
    "Hava güneşliydi ve hafif bir rüzgâr esiyordu.",
    "Gökyüzü biraz bulutluydu ama yağmur yoktu.",
    "Hava serindi, herkes montunu giymişti.",
    "Sokaklar sessizdi, sadece kuş sesleri duyuluyordu.",
]
_DEMO_SCENES = [
    ("parka", ["bankta oturup kitap okudu", "köpeğini uzun uzun gezdirdi",
               "kuşlara ekmek kırıntısı attı", "bir saat boyunca koşu yaptı"]),
    ("pazara", ["taze domates ve biber aldı", "satıcıyla fiyat pazarlığı yaptı",
                "annesine bir demet maydanoz seçti"]),
    ("kütüphaneye", ["sessizce ders çalıştı", "ilginç bir roman ödünç aldı",
                     "eski haritalara bakıp hayallere daldı"]),
    ("sinemaya", ["komedi filmi izleyip kahkahalarla güldü", "mısırını yarıda bitirdi",
                  "film bitince salonda herkesle birlikte alkışladı"]),
    ("denize", ["dalgaların üzerinde yüzdü", "kumdan koca bir kale yaptı", "güneşin batışını izledi"]),
    ("müzeye", ["eski seramikleri hayranlıkla inceledi", "rehberin anlattığı hikâyeleri dinledi",
                "bir sürü fotoğraf çekti"]),
    ("okula", ["fen dersinde deney yaptı", "teneffüste basketbol oynadı", "öğretmenine zor bir soru sordu"]),
    ("mutfağa", ["annesiyle birlikte börek açtı", "çay demleyip herkese ikram etti",
                 "kekin kıvamını bir türlü tutturamadı"]),
]
_DEMO_ENDINGS = [
    "Akşam eve dönünce çok yorgundu ama gayet mutluydu.",
    "Eve dönerken bu günü uzun süre unutmayacağını düşündü.",
    "Sonra güle oynaya evinin yolunu tuttu.",
    "Gece yatağına girerken yarını dört gözle bekliyordu.",
]
_DEMO_FACTS = [
    "Güneş her sabah doğudan doğar ve akşam batıdan batar.",
    "Su yüz derecede kaynar, sıfır derecede donar.",
    "Arılar çiçeklerden nektar toplayarak bal üretir.",
    "Ay, Dünya'nın etrafında yaklaşık bir ayda bir tur atar.",
    "Kediler günün büyük bölümünü uyuyarak geçirir.",
    "Kitap okumak hem kelime hazinesini hem de hayal gücünü geliştirir.",
    "Ağaçlar havadaki karbondioksiti alıp oksijen üretir.",
    "Deniz suyu tuzludur, bu yüzden içmek için uygun değildir.",
    "Yağmur, bulutlardaki su damlacıklarının birleşip ağırlaşmasıyla yağar.",
    "Kuşlar göç mevsiminde binlerce kilometre uçabilir.",
    "İstanbul, iki kıtayı birbirine bağlayan eşsiz bir şehirdir.",
    "Her gün yeterince su içmek vücudun düzenli çalışmasına yardımcı olur.",
]


def build_demo_corpus(n_docs: int = 3000, seed: int = 1337) -> Iterator[str]:
    """Şablonlardan kısa Türkçe hikâye/bilgi dokümanları üretir (sadece demo amaçlı)."""
    rng = random.Random(seed)
    for _ in range(n_docs):
        if rng.random() < 0.7:
            name = rng.choice(_DEMO_NAMES)
            friend = rng.choice([n for n in _DEMO_NAMES if n != name])
            place, acts = rng.choice(_DEMO_SCENES)
            a1, a2 = rng.sample(acts, 2)
            yield " ".join([
                f"{rng.choice(_DEMO_TIMES)} {name} {place} gitti.",
                rng.choice(_DEMO_WEATHER),
                f"Orada {a1}.",
                f"Yolda {friend} ile karşılaştı ve biraz sohbet ettiler.",
                f"Sonra {a2}.",
                rng.choice(_DEMO_ENDINGS),
            ])
        else:
            yield " ".join(rng.sample(_DEMO_FACTS, rng.randint(3, 5)))


# =============================================================================
# 5) VERİ BORU HATTI: temizle -> böl -> tokenize et -> paketle -> GPU'ya besle
# =============================================================================
def prepare_documents(cfg: DataConfig) -> List[str]:
    """Kaynaktan dokümanları okur, temizler ve tekrar edenleri eler."""
    if cfg.hf_dataset:
        source = iter_hf_dataset(cfg)
    elif cfg.data_path:
        source = iter_documents_from_path(cfg.data_path, cfg.doc_split, cfg.max_docs)
    else:
        log.warning("Veri verilmedi -> yerleşik DEMO korpus kullanılıyor (gerçek kalite için kendi verinizi verin)")
        source = build_demo_corpus(cfg.demo_docs)

    cleaner = TextCleaner(min_chars=cfg.min_chars)
    docs: List[str] = []
    seen = set()
    n_raw = 0
    for raw in source:
        n_raw += 1
        text = cleaner.clean(raw)
        if text is None:
            continue
        if cfg.dedupe:
            digest = hashlib.md5(text.encode("utf-8")).digest()
            if digest in seen:
                continue
            seen.add(digest)
        docs.append(text)
    if not docs:
        raise SystemExit("Temizleme sonrası hiç doküman kalmadı. Veri yolunu/min_chars ayarını kontrol edin.")
    log.info("Dokümanlar: ham=%d -> temiz+tekil=%d", n_raw, len(docs))
    return docs


def split_docs(docs: Sequence[str], val_fraction: float) -> Tuple[List[str], List[str]]:
    """Doküman sırasını bozmadan, her k'inci dokümanı validation'a ayırır (deterministik)."""
    if val_fraction <= 0:
        return list(docs), []
    k = max(2, round(1.0 / val_fraction))
    train = [d for i, d in enumerate(docs) if i % k != k - 1]
    val = [d for i, d in enumerate(docs) if i % k == k - 1]
    return train, val


def tokens_from_docs(docs: Sequence[str], tokenizer: BPETokenizer, chunk: int = 512) -> torch.Tensor:
    """Tüm dokümanları <eos> ile ayırarak tek uzun token akışına (packing) çevirir.

    array('i') kullanımı Python listesine göre ~10 kat daha az RAM harcar.
    """
    buf = array("i")
    eos = tokenizer.eos_id
    for i in range(0, len(docs), chunk):
        for ids in tokenizer.encode_batch(docs[i:i + chunk]):
            buf.extend(ids)
            buf.append(eos)
    if len(buf) == 0:
        return torch.zeros(0, dtype=torch.int32)
    dtype = torch.int32 if buf.itemsize == 4 else torch.int64
    return torch.frombuffer(buf, dtype=dtype).clone()


class PackedDataset(Dataset):
    """Token akışından (block_size+1) uzunluğunda pencereler keser.

    x = pencere[:-1], y = pencere[1:]  -> model her konumda bir sonraki tokeni tahmin eder.
    """

    def __init__(self, tokens: torch.Tensor, block_size: int, stride: Optional[int] = None) -> None:
        super().__init__()
        self.tokens = tokens
        self.block_size = block_size
        self.stride = stride or block_size
        usable = tokens.numel() - block_size - 1
        self.n_samples = usable // self.stride + 1 if usable >= 0 else 0

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if i < 0:
            i += self.n_samples
        if not 0 <= i < self.n_samples:
            raise IndexError(i)
        start = i * self.stride
        chunk = self.tokens[start:start + self.block_size + 1].long()
        return chunk[:-1], chunk[1:]


def make_loader(ds: Dataset, batch_size: int, shuffle: bool, drop_last: bool,
                num_workers: int, pin_memory: bool) -> DataLoader:
    """GPU'yu aç bırakmayan DataLoader (pin_memory + prefetch)."""
    kwargs = dict(batch_size=batch_size, shuffle=shuffle, drop_last=drop_last,
                  num_workers=num_workers, pin_memory=pin_memory)
    if num_workers > 0:
        kwargs.update(persistent_workers=True, prefetch_factor=4)
    return DataLoader(ds, **kwargs)


def build_data_pipeline(
    data_cfg: DataConfig, block_size: int, out_dir: Path, device: torch.device, reuse_tokenizer: bool = False,
) -> Tuple[BPETokenizer, DataLoader, Optional[DataLoader]]:
    """Ham veriden eğitim/validation DataLoader'larına giden tüm hat."""
    out_dir = Path(out_dir)
    docs = prepare_documents(data_cfg)
    train_docs, val_docs = split_docs(docs, data_cfg.val_fraction)

    # --- tokenizer: sadece EĞİTİM dokümanlarından öğrenilir (validation sızıntısı olmasın)
    tok_path = out_dir / "tokenizer.json"
    if reuse_tokenizer and tok_path.exists():
        tokenizer = BPETokenizer.load(tok_path)
        log.info("Mevcut tokenizer yüklendi: %s (vocab=%d)", tok_path, tokenizer.vocab_size)
    else:
        log.info("BPE tokenizer eğitiliyor (hedef vocab=%d)...", data_cfg.vocab_size)
        tokenizer = BPETokenizer.train(train_docs, data_cfg.vocab_size, data_cfg.min_frequency)
        tokenizer.save(tok_path)
        tokenizer.export_hf(out_dir / "hf_tokenizer")
        log.info("Tokenizer kaydedildi: %s (vocab=%d)", tok_path, tokenizer.vocab_size)

    # --- tokenize + paketle
    train_tokens = tokens_from_docs(train_docs, tokenizer)
    val_tokens = tokens_from_docs(val_docs, tokenizer) if val_docs else None

    # Doküman sayısı az olduysa validation'ı token akışının sonundan kes
    if val_tokens is None or val_tokens.numel() < block_size + 2:
        val_tokens = None
        n_val = int(train_tokens.numel() * data_cfg.val_fraction)
        if data_cfg.val_fraction > 0 and n_val >= block_size + 2 and train_tokens.numel() - n_val >= block_size + 2:
            val_tokens = train_tokens[-n_val:]
            train_tokens = train_tokens[:-n_val]
    if train_tokens.numel() < block_size + 2:
        raise SystemExit(
            f"Eğitim verisi çok kısa ({train_tokens.numel()} token). Daha fazla veri verin veya block_size'ı küçültün."
        )
    if val_tokens is None:
        log.warning("Validation seti oluşturulamadı -> early stopping/en iyi model seçimi devre dışı")

    train_ds = PackedDataset(train_tokens, block_size, data_cfg.stride)
    batch_size = max(1, min(data_cfg.batch_size, len(train_ds)))
    pin = device.type == "cuda"
    train_loader = make_loader(train_ds, batch_size, True, True, data_cfg.num_workers, pin)
    val_loader = None
    if val_tokens is not None:
        val_ds = PackedDataset(val_tokens, block_size)
        if len(val_ds) > 0:
            val_loader = make_loader(val_ds, batch_size, False, False, data_cfg.num_workers, pin)
    log.info(
        "Token sayısı: train=%s, val=%s | pencere(train)=%d | batch=%d | adım/epoch=%d",
        f"{train_tokens.numel():,}", f"{val_tokens.numel():,}" if val_tokens is not None else "-",
        len(train_ds), batch_size, len(train_loader),
    )
    return tokenizer, train_loader, val_loader


# =============================================================================
# 6) TRANSFORMER MİMARİSİ (GPT tarzı, decoder-only, Pre-LayerNorm)
# =============================================================================
KV = Tuple[torch.Tensor, torch.Tensor]  # bir katmanın (key, value) önbelleği


class LayerNorm(nn.Module):
    """Layer Normalization: x -> (x - mean) / sqrt(var + eps) * gain + bias (son boyut üzerinde)."""

    def __init__(self, dim: int, bias: bool = True, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, self.eps)


class SinusoidalPositionalEncoding(nn.Module):
    """Orijinal Transformer'ın sabit sin/cos konum kodlaması (öğrenilen parametre yok).

    PE(pos, 2i)   = sin(pos / 10000^(2i/d))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
    """

    def __init__(self, d_model: int, max_len: int) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        return x + self.pe[offset:offset + x.size(1)].to(x.dtype)


class LearnedPositionalEncoding(nn.Module):
    """GPT-2 tarzı öğrenilen konum gömmeleri."""

    def __init__(self, d_model: int, max_len: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(max_len, d_model)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        pos = torch.arange(offset, offset + x.size(1), device=x.device)
        return x + self.emb(pos)


class RotaryEmbedding(nn.Module):
    """RoPE: konum bilgisini q/k vektörlerini döndürerek (attention içinde) kodlar."""

    def __init__(self, head_dim: int, max_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        freqs = torch.outer(torch.arange(max_len, dtype=torch.float32), inv_freq)  # (max_len, hd/2)
        emb = torch.cat([freqs, freqs], dim=-1)                                     # (max_len, hd)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    def forward(self, offset: int, T: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.cos[offset:offset + T][None, None], self.sin[offset:offset + T][None, None]


def apply_rotary(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """q, k: (B, n_head, T, head_dim). Vektörün yarılarını 2 boyutlu düzlemde döndürür."""
    cos, sin = cos.to(q.dtype), sin.to(q.dtype)

    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        h = x.size(-1) // 2
        return torch.cat((-x[..., h:], x[..., :h]), dim=-1)

    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


class CausalSelfAttention(nn.Module):
    """Multi-Head Causal Self-Attention.

    Attention(Q,K,V) = softmax(Q K^T / sqrt(d_head) + causal_mask) V
    - use_flash=True  -> fused F.scaled_dot_product_attention (Flash/mem-efficient kernel)
    - use_flash=False -> açık (manuel) matris çarpımı + softmax
    - past_kv verilirse KV-cache ile artımlı (incremental) çözümleme yapılır.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)  # Q,K,V tek matmul'da
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        self.dropout_p = cfg.dropout
        self.use_flash = cfg.use_flash and hasattr(F, "scaled_dot_product_attention")
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)  # True = bakılabilir

    def forward(self, x: torch.Tensor, rope=None, past_kv: Optional[KV] = None,
                use_cache: bool = False) -> Tuple[torch.Tensor, Optional[KV]]:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, nh, T, hd)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if rope is not None:                      # RoPE: q/k mutlak konumlarına göre döner
            q, k = apply_rotary(q, k, rope[0], rope[1])
        if past_kv is not None:                   # önbellekteki geçmiş key/value'ları başa ekle
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        present = (k, v) if use_cache else None

        S = k.size(2)                             # toplam key uzunluğu (geçmiş + yeni)
        p = self.dropout_p if self.training else 0.0
        if self.use_flash:
            if T == 1:                            # tek sorgu: tüm geçmişe bakabilir, maske gerekmez
                y = F.scaled_dot_product_attention(q, k, v, dropout_p=p)
            elif S == T:                          # önbelleksiz tam dizi: yerleşik causal maske
                y = F.scaled_dot_product_attention(q, k, v, dropout_p=p, is_causal=True)
            else:                                 # önbellek + çoklu yeni token: ofsetli maske
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=self.causal_mask[S - T:S, :S], dropout_p=p)
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))  # (B, nh, T, S)
            att = att.masked_fill(~self.causal_mask[S - T:S, :S], float("-inf"))
            att = self.attn_drop(F.softmax(att, dim=-1))
            y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # head'leri birleştir
        return self.resid_drop(self.proj(y)), present


class FeedForward(nn.Module):
    """Konum bazlı Feed-Forward ağı: Linear(C -> 4C) -> GELU -> Linear(4C -> C) -> Dropout."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        hidden = cfg.ffn_mult * cfg.n_embd
        self.fc1 = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        self.fc2 = nn.Linear(hidden, cfg.n_embd, bias=cfg.bias)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class TransformerBlock(nn.Module):
    """Pre-LN blok: x = x + Attn(LN(x));  x = x + FFN(LN(x))  (derin ağlarda daha kararlı)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.ln1 = LayerNorm(cfg.n_embd, cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = LayerNorm(cfg.n_embd, cfg.bias)
        self.mlp = FeedForward(cfg)

    def forward(self, x, rope=None, past_kv=None, use_cache=False):
        a, present = self.attn(self.ln1(x), rope, past_kv, use_cache)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x, present


class GPTOutput(NamedTuple):
    logits: torch.Tensor
    loss: Optional[torch.Tensor]
    past_kvs: Optional[List[KV]]


class GPT(nn.Module):
    """Tam dil modeli: Embedding + Positional Encoding + N x TransformerBlock + LayerNorm + LM head."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        if cfg.pos_encoding == "sinusoidal":
            self.pos_enc = SinusoidalPositionalEncoding(cfg.n_embd, cfg.block_size)
        elif cfg.pos_encoding == "learned":
            self.pos_enc = LearnedPositionalEncoding(cfg.n_embd, cfg.block_size)
        else:
            self.rotary = RotaryEmbedding(cfg.n_embd // cfg.n_head, cfg.block_size, cfg.rope_theta)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = LayerNorm(cfg.n_embd, cfg.bias)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_weights:                       # giriş gömmesi ile çıkış projeksiyonu aynı matris
            self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # GPT-2 tarzı: residual çıkış projeksiyonlarını 1/sqrt(2*n_layer) ile küçült (derinlikte kararlılık)
        for name, p in self.named_parameters():
            if name.endswith("attn.proj.weight") or name.endswith("mlp.fc2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_parameters(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
            if self.cfg.pos_encoding == "learned":
                n -= self.pos_enc.emb.weight.numel()
        return n

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None,
                past_kvs: Optional[List[KV]] = None, use_cache: bool = False,
                last_only: bool = False) -> GPTOutput:
        """idx: (B, T) token id'leri. targets verilirse cross-entropy loss hesaplanır.

        past_kvs : önceki adımların KV-cache'i (inference). last_only: sadece son konumun logits'i (hızlı).
        """
        B, T = idx.shape
        offset = past_kvs[0][0].size(2) if past_kvs is not None else 0
        if offset + T > self.cfg.block_size:
            raise ValueError(f"Bağlam uzunluğu ({offset + T}) block_size'ı ({self.cfg.block_size}) aşıyor")

        x = self.tok_emb(idx)                                   # (B, T, C)
        rope = None
        if self.cfg.pos_encoding == "sinusoidal":
            x = self.pos_enc(x * math.sqrt(self.cfg.n_embd), offset)  # orijinal makaledeki sqrt(d) ölçekleme
        elif self.cfg.pos_encoding == "learned":
            x = self.pos_enc(x, offset)
        else:
            rope = self.rotary(offset, T)
        x = self.drop(x)

        presents: Optional[List[KV]] = [] if use_cache else None
        use_ckpt = self.cfg.gradient_checkpointing and self.training and not use_cache and past_kvs is None
        for i, block in enumerate(self.blocks):
            if use_ckpt:                                         # aktivasyonları geri-yayılımda yeniden hesapla
                x = checkpoint(lambda h, b=block: b(h, rope, None, False)[0], x, use_reentrant=False)
            else:
                x, present = block(x, rope, past_kvs[i] if past_kvs is not None else None, use_cache)
                if use_cache:
                    presents.append(present)
        x = self.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
            return GPTOutput(logits, loss, presents)
        logits = self.lm_head(x[:, -1:, :] if last_only else x)
        return GPTOutput(logits, None, presents)

    def configure_optimizers(self, weight_decay: float, lr: float, betas: Tuple[float, float],
                             device_type: str) -> torch.optim.Optimizer:
        """AdamW: matrisler (>=2D) weight-decay alır; bias/LayerNorm almaz. CUDA'da fused kernel."""
        params = [p for p in self.parameters() if p.requires_grad]
        groups = [
            {"params": [p for p in params if p.dim() >= 2], "weight_decay": weight_decay},
            {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
        ]
        extra = {}
        if device_type == "cuda" and "fused" in inspect.signature(torch.optim.AdamW).parameters:
            extra["fused"] = True
        return torch.optim.AdamW(groups, lr=lr, betas=betas, **extra)


# =============================================================================
# 7) EĞİTİM & OPTİMİZASYON
# =============================================================================
def lr_multiplier(step: int, warmup: int, total: int, min_ratio: float) -> float:
    """Lineer warmup -> cosine decay (lr * min_ratio'ya kadar)."""
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    if step >= total:
        return min_ratio
    progress = (step - warmup) / max(1, total - warmup)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


class EarlyStopping:
    """Validation loss iyileşmezse eğitimi durdurur (overfitting'e karşı geri besleme)."""

    def __init__(self, patience: int, min_delta: float = 0.0) -> None:
        self.patience, self.min_delta = patience, min_delta
        self.best = float("inf")
        self.bad = 0

    def update(self, value: float) -> bool:
        """İyileşme varsa True döner."""
        if value < self.best - self.min_delta:
            self.best, self.bad = value, 0
            return True
        self.bad += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.patience > 0 and self.bad >= self.patience


def _infinite(loader: DataLoader) -> Iterator:
    while True:  # her epoch sonunda DataLoader yeniden karıştırılır
        for batch in loader:
            yield batch


class Trainer:
    """AdamW + LR scheduler + AMP + grad accumulation + clipping + early stopping + checkpoint."""

    def __init__(self, model: GPT, tokenizer: BPETokenizer, train_loader: DataLoader,
                 val_loader: Optional[DataLoader], cfg: TrainConfig, model_cfg: ModelConfig,
                 device: torch.device) -> None:
        self.cfg, self.model_cfg, self.device = cfg, model_cfg, device
        self.tokenizer, self.train_loader, self.val_loader = tokenizer, train_loader, val_loader
        self.out_dir = Path(cfg.out_dir)
        self.raw_model = model.to(device)
        self.model = self.raw_model
        if cfg.compile:
            if hasattr(torch, "compile"):
                log.info("torch.compile aktif (ilk adımlar derleme nedeniyle yavaş olabilir)")
                self.model = torch.compile(self.raw_model)
            else:
                log.warning("Bu torch sürümü torch.compile desteklemiyor -> atlanıyor")
        self.amp_dtype = resolve_amp_dtype(device, cfg.dtype)
        self.scaler = make_grad_scaler(self.amp_dtype == torch.float16 and device.type == "cuda")
        self.optimizer = self.raw_model.configure_optimizers(
            cfg.weight_decay, cfg.lr, (cfg.beta1, cfg.beta2), device.type)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambda s: lr_multiplier(s, cfg.warmup_steps, cfg.max_steps, cfg.min_lr_ratio))
        self.stopper = EarlyStopping(cfg.patience, cfg.min_delta)
        self.step = 0
        self.last_train_loss: Optional[float] = None

    # ---- yardımcılar -----------------------------------------------------------------
    def _to_device(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)

    def _log_metrics(self, row: dict) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with (self.out_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def _save_best(self, val_loss: float) -> None:
        atomic_save({"model": self.raw_model.state_dict(), "model_config": asdict(self.model_cfg),
                     "step": self.step, "val_loss": float(val_loss)}, self.out_dir / "best.pt")

    def _save_last(self) -> None:
        atomic_save({
            "model": self.raw_model.state_dict(), "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(), "scaler": self.scaler.state_dict(),
            "step": self.step, "stopper_best": self.stopper.best, "stopper_bad": self.stopper.bad,
            "model_config": asdict(self.model_cfg), "train_config": asdict(self.cfg),
        }, self.out_dir / "last.pt")

    def load_state(self, ckpt: dict) -> None:
        """last.pt'den eğitimi kaldığı yerden devam ettirir."""
        self.raw_model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        if self.scaler.is_enabled() and ckpt.get("scaler"):
            self.scaler.load_state_dict(ckpt["scaler"])
        self.step = int(ckpt["step"])
        self.stopper.best = float(ckpt.get("stopper_best", float("inf")))
        self.stopper.bad = int(ckpt.get("stopper_bad", 0))
        log.info("Resume: step=%d, en iyi val_loss=%.4f", self.step, self.stopper.best)

    @torch.no_grad()
    def evaluate(self) -> Tuple[float, float]:
        """Validation loss ve perplexity (exp(loss))."""
        self.model.eval()
        total, n = 0.0, 0
        for i, (x, y) in enumerate(self.val_loader):
            if i >= self.cfg.eval_iters:
                break
            x, y = self._to_device(x, y)
            with autocast_ctx(self.device, self.amp_dtype):
                total += self.model(x, y).loss.item()
            n += 1
        self.model.train()
        mean = total / max(n, 1)
        return mean, math.exp(min(mean, 30.0))

    def _maybe_sample(self) -> None:
        if not self.cfg.sample_prompt:
            return
        gen = TextGenerator(self.raw_model, self.tokenizer, self.device, self.amp_dtype)
        text = gen.generate(self.cfg.sample_prompt, GenerationConfig(max_new_tokens=50, temperature=0.8, top_k=40))
        log.info("ÖRNEK  >> %s", text.replace("\n", " / "))
        self.model.train()

    def _eval_and_checkpoint(self) -> bool:
        """Değerlendir, checkpoint'le; early stopping tetiklendiyse True döner."""
        if self.val_loader is None:
            self._save_last()
            self._maybe_sample()
            return False
        val_loss, val_ppl = self.evaluate()
        improved = self.stopper.update(val_loss)
        gap = val_loss - self.last_train_loss if self.last_train_loss is not None else float("nan")
        log.info("EVAL step %d | val_loss %.4f | ppl %.2f | gap(val-train) %+.3f | en iyi %.4f%s",
                 self.step, val_loss, val_ppl, gap, self.stopper.best, "  *" if improved else "")
        self._log_metrics({"step": self.step, "val_loss": val_loss, "val_ppl": val_ppl, "gap": gap})
        if improved:
            self._save_best(val_loss)
        self._save_last()
        self._maybe_sample()
        if self.stopper.should_stop:
            log.warning("Early stopping: %d değerlendirmedir iyileşme yok (overfitting işareti).", self.stopper.bad)
            return True
        return False

    # ---- ana eğitim döngüsü ----------------------------------------------------------
    def train(self) -> None:
        cfg = self.cfg
        self.out_dir.mkdir(parents=True, exist_ok=True)
        micro_bs = self.train_loader.batch_size
        tokens_per_step = micro_bs * self.model_cfg.block_size * cfg.grad_accum_steps
        log.info("Parametre: %.2fM (embedding hariç %.2fM) | cihaz=%s | amp=%s | efektif batch=%d | token/adım=%s",
                 self.raw_model.num_parameters() / 1e6, self.raw_model.num_parameters(True) / 1e6,
                 self.device, self.amp_dtype, micro_bs * cfg.grad_accum_steps, f"{tokens_per_step:,}")

        self.model.train()
        batches = _infinite(self.train_loader)
        window_loss, window_n = 0.0, 0
        t_last = time.time()
        try:
            while self.step < cfg.max_steps:
                self.optimizer.zero_grad(set_to_none=True)
                step_loss = 0.0
                for _ in range(cfg.grad_accum_steps):
                    x, y = self._to_device(*next(batches))
                    with autocast_ctx(self.device, self.amp_dtype):          # ileri yayılım (mixed precision)
                        loss = self.model(x, y).loss / cfg.grad_accum_steps
                    self.scaler.scale(loss).backward()                       # geri yayılım (backpropagation)
                    step_loss += loss.item()
                if not math.isfinite(step_loss):
                    raise RuntimeError("Loss NaN/Inf oldu -> lr'yi düşürün veya --dtype float32 deneyin.")
                grad_norm = 0.0
                if cfg.grad_clip and cfg.grad_clip > 0:                      # gradient patlamasına karşı
                    self.scaler.unscale_(self.optimizer)
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), cfg.grad_clip))
                self.scaler.step(self.optimizer)                             # AdamW güncellemesi
                self.scaler.update()
                self.scheduler.step()                                        # LR güncelle (warmup+cosine)
                self.step += 1
                window_loss += step_loss
                window_n += 1

                if self.step % cfg.log_interval == 0:
                    now = time.time()
                    tps = tokens_per_step * cfg.log_interval / max(now - t_last, 1e-9)
                    t_last = now
                    self.last_train_loss = window_loss / window_n
                    lr = self.scheduler.get_last_lr()[0]
                    log.info("step %6d/%d | loss %.4f | lr %.2e | gnorm %.2f | %s tok/s",
                             self.step, cfg.max_steps, self.last_train_loss, lr, grad_norm, f"{tps:,.0f}")
                    self._log_metrics({"step": self.step, "train_loss": self.last_train_loss, "lr": lr, "tok_s": tps})
                    window_loss, window_n = 0.0, 0

                if self.step % cfg.eval_interval == 0 or self.step == cfg.max_steps:
                    if self._eval_and_checkpoint():
                        break
        except KeyboardInterrupt:
            log.warning("Kullanıcı durdurdu -> last.pt kaydediliyor (--resume ile devam edebilirsiniz)")
            self._save_last()

    def finalize(self) -> None:
        """En iyi ağırlıkları geri yükler ve (varsa) safetensors olarak da dışa aktarır."""
        best = self.out_dir / "best.pt"
        if self.val_loader is None or not best.exists():
            self._save_best(float("nan"))
        else:
            ckpt = safe_torch_load(best)
            self.raw_model.load_state_dict(ckpt["model"])
            log.info("En iyi model geri yüklendi (step %d, val_loss %.4f)", ckpt["step"], ckpt["val_loss"])
        try:
            from safetensors.torch import save_model
            save_model(self.raw_model, str(self.out_dir / "model.safetensors"))
            log.info("model.safetensors yazıldı")
        except Exception as exc:  # safetensors yoksa sorun değil
            log.info("safetensors export atlandı (%s)", type(exc).__name__)


# =============================================================================
# 8) INFERENCE & GENERATION ENGINE
# =============================================================================
def sample_logits(logits: torch.Tensor, history: Optional[torch.Tensor], cfg: GenerationConfig,
                  banned: Sequence[int] = ()) -> torch.Tensor:
    """logits (1, V) -> sonraki token (1, 1). Sıra: yasaklı token -> repetition penalty -> temperature
    -> top-k -> top-p (nucleus) -> çok terimli örnekleme."""
    logits = logits.float().clone()
    if banned:
        logits[:, list(banned)] = float("-inf")
    if cfg.repetition_penalty != 1.0 and history is not None and history.numel() > 0:
        score = torch.gather(logits, 1, history)
        score = torch.where(score < 0, score * cfg.repetition_penalty, score / cfg.repetition_penalty)
        logits.scatter_(1, history, score)
    if cfg.temperature <= 0:                                     # greedy
        return torch.argmax(logits, dim=-1, keepdim=True)
    logits = logits / cfg.temperature
    if cfg.top_k is not None and cfg.top_k > 0:
        kth = torch.topk(logits, min(cfg.top_k, logits.size(-1))).values[:, -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if cfg.top_p is not None and 0.0 < cfg.top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        remove = (probs.cumsum(dim=-1) - probs) > cfg.top_p     # kümülatif olasılığı zaten aşmış kuyruk
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_idx, sorted_logits)
    return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)


class TextGenerator:
    """KV-cache'li, streaming destekli metin üretim motoru."""

    def __init__(self, model: GPT, tokenizer: BPETokenizer, device: torch.device,
                 amp_dtype: Optional[torch.dtype] = None) -> None:
        self.model, self.tok, self.device, self.amp_dtype = model, tokenizer, device, amp_dtype
        self.banned = [i for i in (tokenizer.pad_id, tokenizer.unk_id, tokenizer.bos_id) if i is not None]

    @torch.no_grad()
    def _token_stream(self, prompt_ids: List[int], cfg: GenerationConfig) -> Iterator[int]:
        model, block = self.model, self.model.cfg.block_size
        keep = max(1, int(block * 0.75))          # bağlam dolunca pencere bu kadar tokenle yeniden kurulur
        was_training = model.training
        model.eval()
        try:
            if cfg.seed is not None:
                torch.manual_seed(cfg.seed)
            generated = list(prompt_ids) if prompt_ids else [self.tok.bos_id]
            cache: Optional[List[KV]] = None
            for _ in range(cfg.max_new_tokens):
                with autocast_ctx(self.device, self.amp_dtype):
                    if cfg.use_cache:
                        if cache is not None and cache[0][0].size(2) >= block:
                            cache = None                                # bağlam doldu -> yeniden kur
                        if cache is None:                               # prefill: tüm pencereyi bir kerede işle
                            window = generated if len(generated) <= block - 1 else generated[-keep:]
                            inp = torch.tensor([window], dtype=torch.long, device=self.device)
                            out = model(inp, use_cache=True, last_only=True)
                        else:                                           # decode: yalnızca son token
                            inp = torch.tensor([[generated[-1]]], dtype=torch.long, device=self.device)
                            out = model(inp, past_kvs=cache, use_cache=True, last_only=True)
                        cache = out.past_kvs
                    else:                                               # önbelleksiz (yavaş ama basit) yol
                        inp = torch.tensor([generated[-block:]], dtype=torch.long, device=self.device)
                        out = model(inp, last_only=True)
                history = torch.tensor([generated[-256:]], dtype=torch.long, device=self.device)
                next_id = int(sample_logits(out.logits[:, -1, :], history, cfg, self.banned).item())
                if cfg.stop_at_eos and next_id == self.tok.eos_id:
                    break
                generated.append(next_id)
                yield next_id
        finally:
            model.train(was_training)

    def stream(self, prompt: str, cfg: Optional[GenerationConfig] = None) -> Iterator[str]:
        """Üretilen metni parça parça döndürür (yarım kalan UTF-8 karakterleri bekletir)."""
        cfg = cfg or GenerationConfig()
        new_ids: List[int] = []
        emitted = ""
        for tid in self._token_stream(self.tok.encode(prompt), cfg):
            new_ids.append(tid)
            text = self.tok.decode(new_ids)
            if text.endswith("\ufffd"):           # byte-level BPE: karakter henüz tamamlanmadı
                continue
            yield text[len(emitted):]
            emitted = text
        text = self.tok.decode(new_ids)
        if len(text) > len(emitted):
            yield text[len(emitted):]

    def generate(self, prompt: str, cfg: Optional[GenerationConfig] = None) -> str:
        """prompt + üretilen devam metni."""
        return prompt + "".join(self.stream(prompt, cfg))


def load_for_inference(out_dir: str, device: torch.device, ckpt_name: str = "best.pt") -> Tuple[GPT, BPETokenizer]:
    out = Path(out_dir)
    ckpt_path = out / ckpt_name
    if not ckpt_path.exists() and (out / "last.pt").exists():
        ckpt_path = out / "last.pt"
    if not ckpt_path.exists() or not (out / "tokenizer.json").exists():
        raise SystemExit(f"Checkpoint/tokenizer bulunamadı ({out}). Önce `train` komutunu çalıştırın.")
    ckpt = safe_torch_load(ckpt_path)
    model = GPT(ModelConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, BPETokenizer.load(out / "tokenizer.json")


# =============================================================================
# 9) KENDİ KENDİNİ TEST (GPU gerekmez)
# =============================================================================
def run_self_tests() -> None:
    """Mimarinin matematiksel doğruluğunu doğrular: causal maske, KV-cache, flash==manuel, eğitilebilirlik."""
    torch.manual_seed(0)

    def ok(msg: str) -> None:
        log.info("  [OK] %s", msg)

    for pos in ("sinusoidal", "learned", "rope"):
        cfg = ModelConfig(vocab_size=101, block_size=32, n_layer=2, n_head=4, n_embd=32, dropout=0.0, pos_encoding=pos)
        model = GPT(cfg).eval()
        idx = torch.randint(0, cfg.vocab_size, (2, 16))
        with torch.no_grad():
            out = model(idx, targets=idx)
            assert out.logits.shape == (2, 16, 101), "logits şekli hatalı"
            assert out.loss is not None and torch.isfinite(out.loss), "loss sonlu olmalı"

            base = model(idx).logits
            idx2 = idx.clone()
            idx2[:, -1] = (idx2[:, -1] + 1) % cfg.vocab_size
            assert torch.allclose(base[:, :-1], model(idx2).logits[:, :-1], atol=1e-5), \
                f"[{pos}] gelecek token geçmişi etkiliyor (causal maske hatalı)"

            first = model(idx[:, :10], use_cache=True)                       # KV-cache: tek tek
            parts, cache = [first.logits], first.past_kvs
            for t in range(10, 16):
                step = model(idx[:, t:t + 1], past_kvs=cache, use_cache=True)
                parts.append(step.logits)
                cache = step.past_kvs
            assert torch.allclose(base, torch.cat(parts, dim=1), atol=1e-4), f"[{pos}] KV-cache (tek token) uyuşmuyor"
            chunk = model(idx[:, 10:], past_kvs=first.past_kvs, use_cache=True)  # KV-cache: çoklu token
            assert torch.allclose(base[:, 10:], chunk.logits, atol=1e-4), f"[{pos}] KV-cache (çoklu token) uyuşmuyor"

            manual = GPT(replace(cfg, use_flash=False)).eval()               # flash(SDPA) == manuel attention
            manual.load_state_dict(model.state_dict())
            assert torch.allclose(base, manual(idx).logits, atol=1e-4), f"[{pos}] SDPA ile manuel attention uyuşmuyor"
        ok(f"pos_encoding={pos}: şekiller, causal maske, KV-cache, flash==manuel")

    # eğitilebilirlik: tek batch'i ezberleyebilmeli (backprop + AdamW + clipping)
    cfg = ModelConfig(vocab_size=64, block_size=32, n_layer=2, n_head=4, n_embd=64, dropout=0.0)
    model = GPT(cfg).train()
    opt = model.configure_optimizers(0.0, 3e-3, (0.9, 0.95), "cpu")
    x = torch.randint(0, 64, (4, 32))
    y = torch.roll(x, -1, dims=1)
    first_loss = None
    for _ in range(200):
        opt.zero_grad(set_to_none=True)
        loss = model(x, y).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        first_loss = loss.item() if first_loss is None else first_loss
    assert loss.item() < 0.6 * first_loss, f"model öğrenmiyor ({first_loss:.3f} -> {loss.item():.3f})"
    ok(f"eğitim döngüsü: loss {first_loss:.3f} -> {loss.item():.3f}")

    # tokenizer + üretim motoru
    docs = list(build_demo_corpus(300, seed=1))
    tok = BPETokenizer.train(docs, vocab_size=500, min_frequency=2, show_progress=False)
    sample = "Çocuklar İstanbul'da güzel bir gün geçirdi."
    assert tok.decode(tok.encode(sample), skip_special=False) == sample, "tokenizer encode/decode kayıplı"
    ok(f"byte-level BPE tokenizer: vocab={tok.vocab_size}, encode/decode kayıpsız")

    gcfg = ModelConfig(vocab_size=tok.vocab_size, block_size=64, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    gen = TextGenerator(GPT(gcfg), tok, torch.device("cpu"))
    cfg_a = GenerationConfig(max_new_tokens=100, temperature=0.9, top_k=20, top_p=0.9,
                             repetition_penalty=1.1, seed=0)               # 100 > block_size: cache yeniden kurulumu
    text = gen.generate("Bu sabah", cfg_a)
    assert isinstance(text, str) and text.startswith("Bu sabah")
    greedy = GenerationConfig(max_new_tokens=20, temperature=0.0)
    assert gen.generate("Bu sabah", greedy) == gen.generate("Bu sabah", greedy), "greedy deterministik olmalı"
    ok("üretim motoru: temperature/top-k/top-p/repetition penalty, bağlam taşması, greedy determinizmi")
    log.info("TÜM TESTLER GEÇTİ")


# =============================================================================
# 10) KOMUT SATIRI ARAYÜZÜ
# =============================================================================
def _add_sampling_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out_dir", default="runs/nexus")
    p.add_argument("--ckpt", default="best.pt", help="out_dir içindeki checkpoint dosyası")
    p.add_argument("--max_new_tokens", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.8, help="0 = greedy")
    p.add_argument("--top_k", type=int, default=50, help="0 = kapalı")
    p.add_argument("--top_p", type=float, default=0.95, help="1.0 = kapalı")
    p.add_argument("--repetition_penalty", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no_cache", action="store_true", help="KV-cache'i kapat")
    p.add_argument("--device", default="auto")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="NEXUS AI 2.0: Türkçe decoder-only Transformer sohbet modeli")
    sub = ap.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="tokenizer + model eğit")
    t.add_argument("--out_dir", default="runs/nexus")
    t.add_argument("--preset", choices=sorted(PRESETS), default="tiny")
    g = t.add_argument_group("veri")
    g.add_argument("--data_path", default=None)
    g.add_argument("--hf_dataset", default=None)
    g.add_argument("--hf_config", default=None)
    g.add_argument("--hf_split", default="train")
    g.add_argument("--hf_text_column", default="auto", help="auto: OpenOrca-tr kolonlarını otomatik birleştirir")
    g.add_argument("--max_docs", type=int, default=50000, help="Varsayılan 50.000 satır; 0=tüm veri")
    g.add_argument("--doc_split", choices=["paragraph", "line", "file"], default="paragraph")
    g.add_argument("--demo_docs", type=int, default=3000)
    g.add_argument("--val_fraction", type=float, default=0.05)
    g.add_argument("--vocab_size", type=int, default=8000)
    g.add_argument("--min_frequency", type=int, default=2)
    g.add_argument("--num_workers", type=int, default=0)
    g = t.add_argument_group("model (preset değerlerini ezer)")
    g.add_argument("--n_layer", type=int, default=None)
    g.add_argument("--n_head", type=int, default=None)
    g.add_argument("--n_embd", type=int, default=None)
    g.add_argument("--block_size", type=int, default=None)
    g.add_argument("--dropout", type=float, default=None)
    g.add_argument("--pos_encoding", choices=["sinusoidal", "learned", "rope"], default="sinusoidal")
    g.add_argument("--no_tie_weights", action="store_true")
    g.add_argument("--no_flash", action="store_true")
    g.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing (VRAM tasarrufu)")
    g = t.add_argument_group("eğitim (preset değerlerini ezer)")
    g.add_argument("--batch_size", type=int, default=None)
    g.add_argument("--grad_accum_steps", type=int, default=None)
    g.add_argument("--lr", type=float, default=None)
    g.add_argument("--warmup_steps", type=int, default=None)
    g.add_argument("--max_steps", type=int, default=None)
    g.add_argument("--eval_interval", type=int, default=None)
    g.add_argument("--eval_iters", type=int, default=None)
    g.add_argument("--min_lr_ratio", type=float, default=0.1)
    g.add_argument("--weight_decay", type=float, default=0.1)
    g.add_argument("--grad_clip", type=float, default=1.0)
    g.add_argument("--log_interval", type=int, default=10)
    g.add_argument("--patience", type=int, default=8, help="early stopping sabrı (0=kapalı)")
    g.add_argument("--dtype", default="auto", help="auto|float32|bfloat16|float16")
    g.add_argument("--compile", action="store_true", help="torch.compile")
    g.add_argument("--resume", action="store_true")
    g.add_argument("--seed", type=int, default=1337)
    g.add_argument("--device", default="auto")
    g.add_argument("--sample_prompt", default=None, help="her değerlendirmede örnek üret ('' = kapalı)")

    gp = sub.add_parser("generate", help="metin üret")
    _add_sampling_args(gp)
    gp.add_argument("--prompt", default="")

    cp = sub.add_parser("chat", help="etkileşimli üretim modu")
    _add_sampling_args(cp)

    sub.add_parser("selftest", help="mimari doğruluk testleri")
    return ap


def build_configs(args: argparse.Namespace) -> Tuple[ModelConfig, TrainConfig, DataConfig]:
    """CLI argümanı > preset > varsayılan sırasıyla yapılandırmaları oluşturur."""
    preset = PRESETS[args.preset]

    def pick(name: str):
        v = getattr(args, name, None)
        return v if v is not None else preset[name]

    model_cfg = ModelConfig(
        block_size=pick("block_size"), n_layer=pick("n_layer"), n_head=pick("n_head"), n_embd=pick("n_embd"),
        dropout=pick("dropout"), pos_encoding=args.pos_encoding, tie_weights=not args.no_tie_weights,
        use_flash=not args.no_flash, gradient_checkpointing=args.grad_ckpt,
    )
    sample_prompt = args.sample_prompt
    if sample_prompt is None and not (args.data_path or args.hf_dataset):
        sample_prompt = "Bu sabah"                   # demo korpus Türkçe
    train_cfg = TrainConfig(
        out_dir=args.out_dir, max_steps=pick("max_steps"), grad_accum_steps=pick("grad_accum_steps"),
        lr=pick("lr"), min_lr_ratio=args.min_lr_ratio, weight_decay=args.weight_decay, grad_clip=args.grad_clip,
        warmup_steps=pick("warmup_steps"), eval_interval=pick("eval_interval"), eval_iters=pick("eval_iters"),
        log_interval=args.log_interval, patience=args.patience, dtype=args.dtype, compile=args.compile,
        seed=args.seed, device=args.device, sample_prompt=sample_prompt or None,
    )
    data_cfg = DataConfig(
        data_path=args.data_path, hf_dataset=args.hf_dataset, hf_config=args.hf_config, hf_split=args.hf_split,
        hf_text_column=args.hf_text_column, max_docs=args.max_docs, doc_split=args.doc_split,
        demo_docs=args.demo_docs, val_fraction=args.val_fraction, vocab_size=args.vocab_size,
        min_frequency=args.min_frequency, batch_size=pick("batch_size"), num_workers=args.num_workers,
    )
    return model_cfg, train_cfg, data_cfg


def _gen_cfg_from_args(args: argparse.Namespace) -> GenerationConfig:
    return GenerationConfig(
        max_new_tokens=args.max_new_tokens, temperature=args.temperature,
        top_k=args.top_k if args.top_k > 0 else None, top_p=args.top_p if args.top_p < 1.0 else None,
        repetition_penalty=args.repetition_penalty, use_cache=not args.no_cache, seed=args.seed,
    )


def cmd_train(args: argparse.Namespace) -> None:
    model_cfg, train_cfg, data_cfg = build_configs(args)
    set_seed(train_cfg.seed)
    device = get_device(train_cfg.device)
    out_dir = Path(train_cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    resume_ckpt = None
    if args.resume:
        if (out_dir / "last.pt").exists():
            resume_ckpt = safe_torch_load(out_dir / "last.pt")
            model_cfg = ModelConfig(**resume_ckpt["model_config"])
        else:
            log.warning("--resume verildi ama last.pt yok -> sıfırdan başlanıyor")
    elif (out_dir / "best.pt").exists():
        log.warning("%s dolu: eski checkpoint'lerin üzerine yazılacak", out_dir)

    tokenizer, train_loader, val_loader = build_data_pipeline(
        data_cfg, model_cfg.block_size, out_dir, device, reuse_tokenizer=resume_ckpt is not None)
    model_cfg = replace(model_cfg, vocab_size=tokenizer.vocab_size)
    (out_dir / "config.json").write_text(
        json.dumps({"model": asdict(model_cfg), "train": asdict(train_cfg), "data": asdict(data_cfg)},
                   indent=2, ensure_ascii=False), encoding="utf-8")

    trainer = Trainer(GPT(model_cfg), tokenizer, train_loader, val_loader, train_cfg, model_cfg, device)
    if resume_ckpt is not None:
        trainer.load_state(resume_ckpt)
    trainer.train()
    trainer.finalize()
    log.info("Bitti. Üretmek için:  python %s generate --out_dir %s --prompt \"...\"",
             Path(sys.argv[0]).name, out_dir)


def cmd_generate(args: argparse.Namespace) -> None:
    device = get_device(args.device)
    model, tok = load_for_inference(args.out_dir, device, args.ckpt)
    gen = TextGenerator(model, tok, device, resolve_amp_dtype(device, "auto"))
    print(args.prompt, end="", flush=True)
    for piece in gen.stream(args.prompt, _gen_cfg_from_args(args)):
        print(piece, end="", flush=True)
    print()


def cmd_chat(args: argparse.Namespace) -> None:
    device = get_device(args.device)
    model, tok = load_for_inference(args.out_dir, device, args.ckpt)
    gen = TextGenerator(model, tok, device, resolve_amp_dtype(device, "auto"))
    cfg = _gen_cfg_from_args(args)
    orchestrator = ChatOrchestrator() if ChatOrchestrator is not None else None
    history = orchestrator.memory.pairs() if orchestrator is not None else []
    print("NEXUS AI 2.0 sohbet modu. Komutlar: /temp 0.8  /topk 40  /topp 0.95  /len 150  /reset  /plan  /quit")
    while True:
        try:
            line = input("\n>>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.startswith("/"):
            cmd, *rest = line.split()
            try:
                if cmd in ("/quit", "/exit"):
                    break
                elif cmd == "/temp":
                    cfg.temperature = float(rest[0])
                elif cmd == "/topk":
                    cfg.top_k = int(rest[0]) or None
                elif cmd == "/topp":
                    cfg.top_p = float(rest[0])
                elif cmd == "/len":
                    cfg.max_new_tokens = int(rest[0])
                elif cmd == "/reset":
                    history.clear()
                    if orchestrator is not None: orchestrator.memory.clear()
                    print("Sohbet geçmişi temizlendi.")
                elif cmd == "/plan":
                    if orchestrator is None: print("Planlayıcı kullanılamıyor.")
                    else: print("Plan: " + " → ".join(orchestrator.planner.plan(" ".join(rest))))
                elif cmd == "/rep":
                    cfg.repetition_penalty = float(rest[0])
                else:
                    print("Bilinmeyen komut.")
            except (IndexError, ValueError):
                print("Kullanım: /temp 0.8 | /topk 40 | /topp 0.95 | /len 150 | /rep 1.1 | /quit")
            continue
        prompt = orchestrator.build_prompt(line, history) if orchestrator is not None else ("Kullanıcı: " + line + "\nAsistan:")
        print("Asistan: ", end="", flush=True)
        answer_parts = []
        try:
            for piece in gen.stream(prompt, cfg):
                answer_parts.append(piece)
                print(piece, end="", flush=True)
        except KeyboardInterrupt:
            pass
        answer = "".join(answer_parts).strip()
        history.append((line, answer))
        if orchestrator is not None:
            orchestrator.observe_turn(line, answer)
            orchestrator.save_turn(line, answer)
        print()


def main(argv: Optional[Sequence[str]] = None) -> None:
    for stream in (sys.stdout, sys.stderr):      # Windows konsollarında Türkçe karakter sorunu olmasın
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    args = build_arg_parser().parse_args(argv)
    {"train": cmd_train, "generate": cmd_generate, "chat": cmd_chat,
     "selftest": lambda _a: run_self_tests()}[args.command](args)


if __name__ == "__main__":
    main()
