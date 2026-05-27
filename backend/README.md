# Pixel Drip Local AI Upscale Backend

Local FastAPI service cho AI upscale bằng Real-ESRGAN x4plus.

## Chạy trên Windows

NVIDIA/CUDA:

```powershell
powershell -ExecutionPolicy Bypass -File .\backend\run_backend.ps1
```

DirectML fallback cho Windows GPU khác:

```powershell
powershell -ExecutionPolicy Bypass -File .\backend\run_backend.ps1 -DirectML
```

Service chạy tại `http://127.0.0.1:8765`.

## API

- `GET /health`: kiểm tra provider, model cache, loaded.
- `POST /preload`: tải model trước.
- `POST /upscale`: form-data gồm `image`, `target_width`, `target_height`; trả PNG đúng kích thước.

CPU chỉ dùng để debug:

```powershell
powershell -ExecutionPolicy Bypass -File .\backend\run_backend.ps1 -AllowCpu
```
