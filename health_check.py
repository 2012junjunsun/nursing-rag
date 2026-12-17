"""步骤 1 验收脚本：验证配置加载、路径解析、密钥读取三项功能。

运行方式（在项目根目录）：
    .venv/Scripts/python.exe health_check.py

预期输出三行 [OK]，以及一行提示密钥未填写的警告。
"""

from pathlib import Path

from src.config_loader import PROJECT_ROOT, load_config, load_secret, is_placeholder


def main() -> None:
    print("=== 护理部 RAG 项目 · 步骤 1 骨架验收 ===")

    # 检查 1：项目根目录定位是否正确
    # 不校验文件夹名称：clone 到任意目录名都应能通过自检
    assert (PROJECT_ROOT / "config" / "config.yaml").is_file(), f"根目录定位错误: {PROJECT_ROOT}"
    print(f"[OK] 项目根目录: {PROJECT_ROOT}")

    # 检查 2：配置加载与路径解析
    config = load_config()
    patient_path = Path(config["paths"]["data_patient"])
    documents_path = Path(config["paths"]["data_documents"])
    assert patient_path.is_absolute(), "路径未解析为绝对路径"
    assert patient_path.exists() and documents_path.exists(), "目录缺失"
    print(f"[OK] 配置加载成功，双通路目录分离:")
    print(f"     通路A(患者数据,不上云): {patient_path}")
    print(f"     通路B(制度文档,可上云): {documents_path}")

    # 检查 3：密钥读取（只判断是否填写，绝不打印密钥本身）
    api_key = load_secret("DEEPSEEK_API_KEY")
    if is_placeholder(api_key):
        print("[WARN] API 密钥尚未填写真实值，请在 config/.env 中填入")
    else:
        print(f"[OK] API 密钥已读取（长度 {len(api_key)}，内容已隐藏）")

    # 显示关键参数
    print(f"[OK] 模型: {config['llm']['provider']} / {config['llm']['model']}")
    print(f"     相似度阈值: {config['llm']['similarity_threshold']} (反幻觉)")
    print(f"     temperature: {config['llm']['temperature']} (反幻觉)")


if __name__ == "__main__":
    main()
