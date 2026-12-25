# 生产镜像：slim 基础镜像 + 非 root 运行（安全基线）
# 版本与本地开发/测试环境保持一致（Python 3.13）
FROM python:3.13-slim

WORKDIR /app

# 先装依赖（利用 Docker 层缓存，代码变更不触发重装）
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# 非 root 用户运行（容器安全最佳实践）
RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

# 生产启动：多 worker 由 --workers 控制，按需调整
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
