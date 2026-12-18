# 编译期末报告

最新报告请从仓库根目录运行 `bash docs/final/build.sh --extended`。入口为 [extended.tex](extended.tex)，输出为 [final_report_extended.pdf](../final_report_extended.pdf)。图表已随源码保存。更新实验数据后，按[公开数据复现说明](../reproduce_extended.md)和[本校评估说明](../campustaco_final.md)重新生成表格与图。本校部分使用 `python tools/tables_campustaco_final.py`。独立源码压缩包 `runs/campustaco_final/neurips-source.zip` 将此入口重命名为 `main.tex`，解压后可直接执行 `latexmk -pdf main.tex`。

如需重新生成初版，请从仓库根目录运行 `bash docs/final/build.sh`。脚本使用 `latexmk` 和 pdfLaTeX 编译 [report.tex](report.tex)，将结果写入 [docs/final_report.pdf](../final_report.pdf)。中间文件及日志保留在 `docs/final/build/`。若交叉引用或文献引用未解析，脚本会停止导出。

本机使用独立安装的 TeX Live 2026、pdfTeX 1.40.29 和 latexmk 4.90。脚本优先使用仓库内的 `.local/texlive/bin/x86_64-linux/`，否则使用系统环境中的命令。安装了完整版 TeX Live 的机器可直接编译。

在未安装 TeX 的 Linux x86-64 新环境中，可从仓库根目录执行以下命令安装 [TinyTeX-1](https://github.com/rstudio/tinytex-releases) 和附加宏包。每日构建版会随上游更新。

```bash
mkdir -p .local/texlive
curl -fLsS --retry 3 https://github.com/rstudio/tinytex-releases/releases/download/daily/TinyTeX-1-linux-x86_64.tar.xz -o .local/TinyTeX.tar.xz
tar -xf .local/TinyTeX.tar.xz --strip-components=1 -C .local/texlive
export PATH="$PWD/.local/texlive/bin/x86_64-linux:$PATH"
tlmgr install latexmk environ microtype units multirow enumitem siunitx caption placeins mathtools times helvetic courier psnfss xurl cm-super
bash docs/final/build.sh --extended
```

## 样式来源和使用说明

[neurips_2026.sty](neurips_2026.sty) 原样提取自 [NeurIPS 2026 征稿页](https://neurips.cc/Conferences/2026/CallForPapers)提供的[官方压缩包](https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip)。样式文件标注修订日期为 2026 年 1 月 29 日，署名 Roman Garnett 和此前样式的多位作者。其 SHA-256 为 `c3fc2894e83d2517ca18b66741d6c595986d97957dc08ec08bb2125a7ec4555a`。

按压缩包内 `neurips_2026.tex` 的说明，本课程报告使用 `preprint` 选项显示作者并保留预印本页脚。该选项允许分发预印本，须避免声称向某会议投稿。`final` 选项仅供会议已录用稿件使用。官方压缩包未随附单独的样式文件许可声明，原文件署名与说明均已保留。
