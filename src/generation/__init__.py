"""生成层：Prompt 工程与上下文组装。

步骤 10 起启用。本包内的模块默认不调用任何云端 API。

这里不做包级预导入：若 `__init__.py` 提前 import 子模块，
用 `python -m src.generation.prompt_builder` 运行时会触发
"found in sys.modules prior to execution" 警告。
统一写成 `from src.generation.prompt_builder import ...` 即可。
"""
