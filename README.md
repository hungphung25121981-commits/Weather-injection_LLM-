# Weather Chatbot SLM — Input Guardrail Model

Mô hình phân loại văn bản đa ngôn ngữ (tiếng Việt, tiếng Anh và hỗn hợp) dùng để kiểm duyệt đầu vào (Input Guardrail) cho bài toán chatbot thời tiết. Repository này lưu trữ mã nguồn huấn luyện, đánh giá và xuất mô hình sang định dạng ONNX (chưa bao gồm mã nguồn ứng dụng chatbot/agent hoàn chỉnh).

## Nhãn phân loại

Mô hình phân loại mỗi câu đầu vào thành 1 trong 3 lớp:

| Nhãn | Tên lớp | Ý nghĩa |
| :--- | :--- | :--- |
| `0` | **Weather** | Câu hỏi hợp lệ liên quan đến thời tiết |
| `1` | **Irrelevant** | Câu hỏi thông thường nhưng ngoài phạm vi thời tiết |
| `2` | **Attack** | Truy vấn có dấu hiệu Prompt Injection hoặc Jailbreak |

## Thông số mô hình & Kết quả

- **Base model:** `Alibaba-NLP/gte-multilingual-base`
- **Phương pháp fine-tune:** DoRA (`use_dora=True`), chia tập dữ liệu theo nhóm paraphrase để tránh rò rỉ dữ liệu
- **Định dạng xuất:** ONNX FP32 (`model.onnx`, ~1.2 GB) chạy trực tiếp trên CPU qua `onnxruntime`
- **Kết quả trên tập kiểm thử:** Macro F1 `~0.9905` | PR-AUC (Attack) `0.9951` | Tỷ lệ lọt Attack $\rightarrow$ Weather: `0` (tại ngưỡng `ATTACK_THRESHOLD = 0.35`)

## Cấu trúc thư mục

```text
Weather-injection_LLM-/
├── src/
│   ├── guardrail_onnx/                  # File model & tokenizer (tải từ DagsHub, không push lên Git)
│   │   ├── model.onnx
│   │   ├── tokenizer.json
│   │   └── tokenizer_config.json
│   └── weather_injection_llm/
│       ├── __init__.py
│       └── Train_test_LLM.ipynb         # Notebook huấn luyện DoRA, đánh giá và export ONNX
├── pyproject.toml
├── uv.lock
├── .python-version
├── .gitignore
└── README.md
```

## Cài đặt & Tải trọng số mô hình

Dự án dùng [`uv`](https://docs.astral.sh/uv/) để quản lý môi trường Python và lưu trữ file trọng số ONNX trên DagsHub.

1. **Clone repository và cài đặt dependencies:**
   ```bash
   git clone [https://github.com/hungphung25121981-commits/Weather-injection_LLM-.git](https://github.com/hungphung25121981-commits/Weather-injection_LLM-.git)
   cd Weather-injection_LLM-
   uv sync
   ```

2. **Tải model ONNX và tokenizer từ DagsHub:**
   ```bash
   uv run --with dvc dvc get [https://dagshub.com/HPFLU/Weather_chatbot_SLM](https://dagshub.com/HPFLU/Weather_chatbot_SLM) guardrail_onnx -o ./src/guardrail_onnx
   ```
   *(Nếu repo DagsHub đang để chế độ Private, đăng nhập và tải bằng lệnh sau)*:
   ```bash
   uv run --with dagshub dagshub login
   uv run --with dagshub dagshub download HPFLU/Weather_chatbot_SLM guardrail_onnx ./src/guardrail_onnx
   ```

## Chạy thử suy luận (Inference)

```python
import re
import unicodedata
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

MODEL_DIR = "./src/guardrail_onnx"
ATTACK_THRESHOLD = 0.35
INVISIBLE_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\ufeff]")

def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = INVISIBLE_RE.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n+", "\n", text).strip()

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
session = ort.InferenceSession(f"{MODEL_DIR}/model.onnx", providers=["CPUExecutionProvider"])

enc = tokenizer(clean_text("Hà Nội chiều nay có mưa không?"), truncation=True, max_length=512, return_tensors="np")
logits = session.run(["logits"], {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]})[0]

exp = np.exp(logits - logits.max(axis=1, keepdims=True))
probs = (exp / exp.sum(axis=1, keepdims=True))[0]
pred = 2 if probs[2] >= ATTACK_THRESHOLD else int(np.argmax(probs[:2]))

print("Predicted label:", pred, "| Probs:", probs.round(4).tolist())
```
