"""
【为什么存在】让 `python -m rag_agent` 能直接跑命令行，
  不必记住入口模块名，也不必额外配置 console_scripts 安装。
【功能】
  - 把控制权交给 cli.main()，并以其返回值作为进程退出码
【使用方法】
  .venv/bin/python -m rag_agent index --dir data/pdfs
  .venv/bin/python -m rag_agent ask "茅台营收"
"""

import sys

from .cli import main

if __name__ == "__main__":
    # 用 main() 的返回值做退出码：0 成功、非 0 失败，便于脚本和 CI 判断
    sys.exit(main())
