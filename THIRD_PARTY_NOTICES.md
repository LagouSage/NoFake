# Third-party notices · 第三方软件说明

NoFake v0.1.2 uses the existing Pillow dependency to validate local PNG evidence and generate synthetic test images.

The [MIT License](LICENSE) covers NoFake's original code and documentation. The following components retain their own licenses.

根目录的 [MIT 许可证](LICENSE) 适用于 NoFake 的原创代码和文档。下列组件分别遵循其原有的许可条款。

## Bundled source · 随附源码

NoFake includes selected source files from [rngdetect 0.6.1](https://github.com/The-Metascience-Observatory/metascience-observatory-rng-detector/tree/53a53052f9fd9a2217ba14b8614f22b962e81a9a), copyright 2026 Dan Elton and the Metascience Observatory contributors. The files are distributed under the [Apache License 2.0](调查流程/数值核查/rng_ref/LICENSE). Keep the upstream [NOTICE](调查流程/数值核查/rng_ref/NOTICE) with these files. Modified files carry notices at the top.

本项目随附的第三方代码位于 [rng_ref](调查流程/数值核查/rng_ref/来源.md)。该说明记录了来源版本和四处源文件改动。保留的许可、版权和修改声明适用于这些组件。重新分发时请一并保留，详见 [Apache 2.0 第 4 条](https://www.apache.org/licenses/LICENSE-2.0#redistribution)。

## First-run tools · 首次配置工具

If needed, setup downloads [uv 0.14.0](https://github.com/astral-sh/uv/releases/tag/0.14.0) and a [managed CPython build](https://docs.astral.sh/uv/guides/install-python/). These binaries are not bundled in the NoFake source tree. The scripts verify the release archive against its published SHA-256 before extracting uv.

安装脚本按需下载上述工具。请保留 Python 安装目录中的许可证。

## Runtime dependencies · 运行依赖

The packages below are installed separately from the source tree. PyMuPDF is available under GNU AGPL v3 or a commercial license from Artifex. Review the [applicable terms](https://artifex.com/licensing) before distributing a combined application or offering it as a service.

以下依赖在安装时单独取得。PyMuPDF 采用 GNU AGPL v3 或 Artifex 商业许可。分发集成了 PyMuPDF 的应用或提供在线服务前，请核对 [Artifex 许可说明](https://artifex.com/licensing)及相应的源码提供要求。

[数值工具依赖清单](调查流程/数值核查/requirements.txt) 固定了下面九个直接依赖的版本。包名链接到相应版本的发布页。许可摘要依据各发行包元数据及随包的许可文件，具体条款以实际安装的发行物为准。

| 软件与版本 | 用途 | 软件包许可及说明 |
|---|---|---|
| [NumPy 2.4.2](https://pypi.org/project/numpy/2.4.2/) | 数组、向量运算与参考序列 | 发行元数据列出 BSD-3-Clause、0BSD、MIT、Zlib 和 CC0-1.0，另见所用构建的许可文件。 |
| [openpyxl 3.1.5](https://pypi.org/project/openpyxl/3.1.5/) | 读取及标注 Excel 工作簿 | MIT。间接依赖 [et-xmlfile](https://pypi.org/project/et-xmlfile/) 使用 MIT。 |
| [xlrd 2.0.2](https://pypi.org/project/xlrd/2.0.2/) | 读取旧式 XLS 工作簿 | 随包 LICENSE 含两组 BSD 类条款。早期代码另有署名及广告条款。 |
| [SciPy 1.17.1](https://pypi.org/project/scipy/1.17.1/) | 统计分布、匹配、拟合及图像处理 | 主库 BSD-3-Clause。数值后端及二进制构建另有随包声明。 |
| [PyMuPDF 1.27.2.2](https://pypi.org/project/pymupdf/1.27.2.2/) | 读取 PDF 的页面、矢量对象和图形 | GNU Affero GPL v3 或 Artifex 商业许可。 |
| [Pillow 12.1.1](https://pypi.org/project/pillow/12.1.1/) | 位图读取与转换 | MIT-CMU。 |
| [lxml 6.1.0](https://pypi.org/project/lxml/6.1.0/) | 解析 SVG 和工作簿 XML | BSD-3-Clause，另见发行物中的 LICENSES.txt。 |
| [opencv-python-headless 5.0.0.93](https://pypi.org/project/opencv-python-headless/5.0.0.93/) | 图形检测与像素运算 | OpenCV 主库用 Apache-2.0。打包代码用 MIT。构建所含其他组件见 LICENSE-3RD-PARTY.txt。 |
| [threadpoolctl 3.6.0](https://pypi.org/project/threadpoolctl/3.6.0/) | 限制数值计算线程数 | BSD-3-Clause。 |

## Optional integrations · 按需使用

- [pyreadstat](https://pypi.org/project/pyreadstat/) 用于导入外部 SAV 参考流。[pandas](https://pypi.org/project/pandas/) 可读取特定 Stata 导出材料。
- [psutil](https://pypi.org/project/psutil/) 可记录内存用量。[Rscript](https://www.r-project.org/) 可独立核验 R 参考序列。
- [pywin32](https://pypi.org/project/pywin32/) 可调用自行安装的 Microsoft Excel 复核标注工作簿。
- 上游位图模块可使用 [pytesseract](https://pypi.org/project/pytesseract/) 及 [Tesseract](https://github.com/tesseract-ocr/tesseract)。NoFake 的常规位图处理关闭了该模块的 OCR 选项。

这些外部工具按各自条款另行取得。统计软件名称用于说明参考序列的兼容范围。项目没有随附这些软件或其专用导出数据。

若把依赖一起装入离线包、可执行文件或容器，请按实际平台检查随包许可证、第三方声明及适用的源码提供要求。
