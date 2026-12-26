import sys
import os

# 保证从项目根目录能导入 app 包
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.ingestion import build_vectorstore

if __name__ == "__main__":
    build_vectorstore()