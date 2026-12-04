import os
import argparse
import numpy as np
import torch

from config import Config
from ai.tokenizer import ChessTokenizer
from ai.network import ChessGPT


# Lớp bọc trả về duy nhất tensor Logits để xuất đồ thị ONNX gọn sạch
class _LogitsOnlyWrapper(torch.nn.Module):
    def __init__(self, model: ChessGPT):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        logits, _ = self.model(input_ids)
        return logits


# Chuyển đổi trọng số PyTorch (.pt) sang định dạng ONNX và lượng tử hóa INT8 phục vụ suy luận CPU trên Web
def export_to_onnx(
    checkpoint_path: str = Config.BEST_MODEL_PATH,
    vocab_path: str = Config.VOCAB_PATH,
    onnx_path: str = Config.ONNX_MODEL_PATH,
    int8_path: str = Config.ONNX_INT8_MODEL_PATH,
    quantize_int8: bool = True,
):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {checkpoint_path}")

    tokenizer = ChessTokenizer.load(vocab_path)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_cfg = ckpt.get(
        "model_config",
        {
            "vocab_size": tokenizer.vocab_size,
            "context_length": Config.CONTEXT_LENGTH,
            "embed_dim": Config.EMBED_DIM,
            "num_heads": Config.NUM_HEADS,
            "num_layers": Config.NUM_LAYERS,
            "dropout": 0.0,
            "pad_id": tokenizer.pad_id,
        },
    )
    model_cfg["dropout"] = 0.0

    model = ChessGPT(**model_cfg)
    raw_state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(raw_state, strict=True)
    model.eval()

    wrapper = _LogitsOnlyWrapper(model)
    sample_moves = ["e2e4", "e7e5", "g1f3"]
    sample_ids = [tokenizer.bos_id] + [
        tokenizer.token_to_id[m] for m in sample_moves if m in tokenizer.token_to_id
    ]
    dummy_input = torch.tensor([sample_ids], dtype=torch.long)

    os.makedirs(os.path.dirname(os.path.abspath(onnx_path)), exist_ok=True)
    export_kwargs = dict(
        f=onnx_path,
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size", 1: "seq_len"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(wrapper, (dummy_input,), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, (dummy_input,), **export_kwargs)

    fp32_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    print(f"Đã xuất ONNX FP32: {onnx_path} ({fp32_mb:.1f} MB)")

    # Đối chiếu sai số đầu ra giữa PyTorch và ONNX Runtime
    import onnxruntime as ort

    with torch.no_grad():
        pt_logits = wrapper(dummy_input).numpy()

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_logits = sess.run(["logits"], {"input_ids": dummy_input.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    pt_top1 = int(np.argmax(pt_logits[0, -1]))
    ort_top1 = int(np.argmax(ort_logits[0, -1]))
    print(
        f"Kiểm định FP32 | Max diff: {max_diff:.5f} | "
        f"Top-1 PyTorch: {tokenizer.id_to_token[pt_top1]} | ONNX: {tokenizer.id_to_token[ort_top1]}"
    )

    if quantize_int8:
        from onnxruntime.quantization import quantize_dynamic, QuantType

        quantize_dynamic(
            model_input=onnx_path,
            model_output=int8_path,
            weight_type=QuantType.QUInt8,
        )
        int8_mb = os.path.getsize(int8_path) / (1024 * 1024)
        q_sess = ort.InferenceSession(int8_path, providers=["CPUExecutionProvider"])
        q_logits = q_sess.run(["logits"], {"input_ids": dummy_input.numpy()})[0]
        q_top1 = int(np.argmax(q_logits[0, -1]))
        print(
            f"Đã xuất ONNX INT8: {int8_path} ({int8_mb:.1f} MB) | "
            f"Top-1 INT8: {tokenizer.id_to_token[q_top1]}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Xuất mô hình ChessGPT sang ONNX / INT8")
    parser.add_argument("--checkpoint", type=str, default=Config.BEST_MODEL_PATH)
    parser.add_argument("--vocab", type=str, default=Config.VOCAB_PATH)
    parser.add_argument("--out", type=str, default=Config.ONNX_MODEL_PATH)
    parser.add_argument("--out-int8", type=str, default=Config.ONNX_INT8_MODEL_PATH)
    parser.add_argument("--no-int8", action="store_true")
    args = parser.parse_args()

    export_to_onnx(
        checkpoint_path=args.checkpoint,
        vocab_path=args.vocab,
        onnx_path=args.out,
        int8_path=args.out_int8,
        quantize_int8=not args.no_int8,
    )