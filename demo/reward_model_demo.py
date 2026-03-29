# 原始来源: class/lec14/reward_model_demo.py

import runpy


def main() -> None:
    """
    功能: 运行对应的迁移后演示模块。
    输入数据形状:
    - 无。
    输出数据形状:
    - 返回值: None，执行模块副作用（打印日志/生成文件）。
    """
    runpy.run_module("zodiacllm.reward.reward_model", run_name="__main__")


if __name__ == "__main__":
    main()
