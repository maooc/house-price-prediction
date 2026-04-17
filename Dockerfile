# 使用完整版 Python 镜像（包含编译工具，避免 apt-get）
FROM python:3.10 AS builder

# 设置工作目录
WORKDIR /build

# 复制并安装 Python 依赖
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# 第二阶段：生产环境
FROM python:3.10-slim AS production

# 设置环境变量
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=5001 \
    MODEL_DIR=/app/models \
    DATASET_DIR=/app/datasets \
    FLASK_ENV=production

# 创建非 root 用户
RUN groupadd -r appgroup && useradd -r -g appgroup appuser

# 设置工作目录
WORKDIR /app

# 安装运行时依赖（curl 用于健康检查）
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    || echo "Warning: apt-get failed, continuing without curl"

# 从构建阶段复制已安装的依赖
COPY --from=builder /root/.local /home/appuser/.local

# 确保用户有权限访问依赖
RUN chown -R appuser:appgroup /home/appuser/.local

# 创建必要的目录
RUN mkdir -p /app/models /app/datasets && \
    chown -R appuser:appgroup /app

# 切换到非 root 用户
USER appuser

# 更新 PATH
ENV PATH=/home/appuser/.local/bin:$PATH

# 复制项目源码
COPY --chown=appuser:appgroup app.py .
COPY --chown=appuser:appgroup generate_data.py .
COPY --chown=appuser:appgroup train.py .
COPY --chown=appuser:appgroup requirements.txt .

# 生成数据和训练模型
RUN python generate_data.py && python train.py

# 暴露端口
EXPOSE 5001

# 健康检查（使用 Python 内置方式作为备选）
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5001/health')" || exit 1

# 启动应用
CMD ["python", "app.py"]
