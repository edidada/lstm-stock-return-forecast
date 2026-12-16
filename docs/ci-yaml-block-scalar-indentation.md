# 为什么 `run: |` 块里的第 0 列注释会让 GitHub Actions 工作流解析失败

## 现象

某次提交把 `ci.yml` 里一行注释写在了第 0 列：

```yaml
      - name: Install dependencies (CPU torch)
        run: |
          python -m pip install --upgrade pip
          pip install --index-url https://download.pytorch.org/whl/cpu torch
#          pip install torch --index-url https://download.pytorch.org/whl/cu121
          pip install pandas numpy pytest
```

GitHub Actions 的运行记录表现为：push 触发后 0 秒即失败，`gh run view` 提示 `This run likely failed because of a workflow file issue.`，拿不到任何 job 日志。本地用 PyYAML 解析直接报错：

```text
yaml.parser.ParserError: while parsing a block mapping
  in ".github/workflows/ci.yml", line 21, column 9
expected <block end>, but found '<scalar>'
  in ".github/workflows/ci.yml", line 26, column 11
```

## 原因

`run: |` 是 YAML 的**字面块标量**（literal block scalar）。块标量的结束规则不是“遇到 `#` 或空行”，而是 **缩进**：

1. 块标量的内容由第一行非空内容确定缩进基准，这里是 10 个空格。
2. 之后只要某一行不是空行、且缩进小于 10 个空格，块标量就**立即结束**。
3. 第 0 列的 `# ...` 虽然看起来像 YAML 注释，但在块标量内部它只是普通内容；恰恰因为它缩进为 0，解析器认为 `run: |` 的块在这里已经终止。
4. 紧接着下一行 `          pip install pandas numpy pytest` 缩进 10 个空格，而此时解析器已经回到 mapping 层级（第 21 行 `run:` 所在的块），它期待的是下一个键（`- name:` 或同级的 key），却遇到了一个孤立的标量，于是报 `expected <block end>, but found '<scalar>'`。

可以把它想成 Python 的缩进块：块标量的“块”被第 0 列这一行提前关闭了，后面的缩进行变成了语法错误。反过来，如果这行注释也在块内（缩进 ≥ 10 个空格），它会被原样当作文本传给 shell；在 `bash` 里以 `#` 开头的行本来就是注释，所以不会影响执行。

## 两种都合法的写法

写法一：注释缩进到与块内容对齐（留在 shell 脚本里，运行时被 bash 当注释忽略）

```yaml
        run: |
          python -m pip install --upgrade pip
          pip install --index-url https://download.pytorch.org/whl/cpu torch
          # pip install torch --index-url https://download.pytorch.org/whl/cu121
          pip install pandas numpy pytest
```

写法二：注释放到 `run:` 之前，作为 YAML 自身的注释（不进入脚本内容）

```yaml
      # 如需 GPU 版 torch，可改用 cu121 索引
      - name: Install dependencies (CPU torch)
        run: |
          python -m pip install --upgrade pip
          pip install --index-url https://download.pytorch.org/whl/cpu torch
          pip install pandas numpy pytest
```

## 同类易错点

- 块标量内任何行只要缩进小于基准（不只是 `#` 注释），都会被当成块结束，包括误顶格的空注释行、粘贴进来的命令、结尾的 `---`。
- `run: >`（折叠块标量）规则相同。
- 多行 `run: |` 中混入第 0 列注释，在 VS Code 等编辑器里看起来只是注释，但 YAML 解析器不认，容易漏检。
- 空行可以出现在块标量内（不会终止块），但带内容且缩进不足的行不行。

## 预防与排查

1. 本地先做 YAML 语法校验，再 push：

```bash
python -c "import yaml; yaml.safe_load(open('.github/workflows/ci.yml', encoding='utf-8')); print('yaml ok')"
```

2. 用 `node` 的 `yaml` 包或 `actionlint` 做更严格的 Actions 语义检查。
3. Actions 出现“0 秒失败 + workflow file issue + 无 job 日志”时，优先怀疑 YAML 解析问题，而不是 runner 或代码问题。
4. 多行脚本统一用编辑器块缩进，不要把注释顶到第 0 列。