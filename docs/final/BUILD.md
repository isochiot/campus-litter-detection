# 编译期末报告

从项目根目录执行 `bash docs/final/build.sh`（也接受 `--extended`）。脚本通过 latexmk 和 pdfLaTeX 编译 [extended.tex](extended.tex)，将中间文件写入 `docs/tmp/build/`。引用检查通过后，脚本只更新 [当前期末报告](../final_report_revised.pdf)。

也可以把 [Overleaf 源码包](neurips-source.zip) 上传至 Overleaf，选择 pdfLaTeX 并以 `main.tex` 为入口。包中的 `main.tex` 对应本目录的 `extended.tex`。编译所需图表已随附，无需数据集或模型权重。

更新实验结果时，参见[公开数据复现说明](../guides/reproduce_extended.md)和[本校评估说明](../guides/campustaco_final.md)。

## 查看和编译原稿

[期末原稿](../archive/reports/final_report_extended.pdf)及[初版](../archive/reports/final_report.pdf)共用[归档源码](../archive/reports/final/)。如需复查旧版排版，可将输出写入临时目录，保留归档文件。

```bash
mkdir -p docs/tmp/original docs/tmp/initial
cd docs/archive/reports/final
latexmk -pdf -outdir=../../../tmp/original extended.tex
latexmk -pdf -outdir=../../../tmp/initial report.tex
```

## 安装环境

在未安装 TeX 的 Linux x86-64 新环境中，可从仓库根目录执行以下命令安装 [TinyTeX-1](https://github.com/rstudio/tinytex-releases) 和附加宏包。每日构建版会随上游更新。

```bash
mkdir -p .local/texlive
curl -fLsS --retry 3 https://github.com/rstudio/tinytex-releases/releases/download/daily/TinyTeX-1-linux-x86_64.tar.xz -o .local/TinyTeX.tar.xz
tar -xf .local/TinyTeX.tar.xz --strip-components=1 -C .local/texlive
export PATH="$PWD/.local/texlive/bin/x86_64-linux:$PATH"
tlmgr install latexmk pgf environ microtype units multirow enumitem siunitx caption placeins mathtools times helvetic courier psnfss xurl cm-super
bash docs/final/build.sh --extended
```

## 样式来源和使用说明

提交版使用课程指定的 [NeurIPS 2025 官方模板](https://media.neurips.cc/Conferences/NeurIPS2025/Styles.zip)中的 [neurips_2025.sty](neurips_2025.sty)，保留原样式与署名。样式文件 SHA-256 为 `67a960f35da6fecb5a0ce0202fa400459f4c8bb6c294f1a3fdd82fbbd39244c2`。`preprint` 选项用于显示作者姓名，课程报告在 `extended.tex` 中单独隐藏了首页的预印本标记。

历史版本保留原有的 [NeurIPS 2026 样式](../archive/reports/final/neurips_2026.sty)。
