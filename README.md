# RuFLEX V1.4 Alpha

**Linux x64 / Studio — предварительная версия (alpha), не production-релиз.** Объединены PR №11 и архив V1.4. Для установки используйте [START_HERE_RU.md](START_HERE_RU.md): `bash INSTALL.sh`, затем `bash START.sh`. Интерфейс по умолчанию русскоязычный.

Квалификация конкретной сборки подтверждается успешными [GitHub Actions](https://github.com/fims9000/RuFLEX/actions) и артефактом `RuFLEX-V1.4-Alpha-linux-x64` с SHA256 и идентификатором исходного коммита. До прохождения всех обязательных проверок ветка остаётся кандидатом. Windows — экспериментальная поддержка, не входит в критерии этой alpha-поставки; [историческая инструкция](00_START_RU.md). Научные протоколы и замороженные результаты не изменяются.

Linux x64 qualification of the original Alpha is recorded for commit `5fcf1956d62d8ce4b80c03e0ee4c3f5655c826fb` in [CI run 47548408260](https://github.com/fims9000/RuFLEX/actions/runs/47548408260); [verified source archive](https://github.com/fims9000/RuFLEX/actions/runs/47548408260/artifacts/15945495601). See [V1.4 release status](docs/releases/V1_4_ALPHA_RU.md) for the exact revision, supported model routes and the status of subsequent changes. A later source change is not qualified merely because the original run passed.

**RuFLEX is a local-first engineering Studio for building, inspecting and
auditing fuzzy, neuro-fuzzy and classical ML systems as persistent evidence
chains — not as a sequence of disposable notebook outputs.**

It is designed for the moment after a model has produced a metric: when a team
must still answer which data, preprocessing, model revision, validation rule,
explanation and policy produced that result, whether those objects can be
reopened, and what the result does *not* establish.

RuFLEX does not promise to solve underspecification, prove causal explanations,
guarantee generalization or turn a confidence score into a safety claim. It
makes the relevant product evidence explicit, linked and inspectable.

## V1.4 Alpha and the governed runtime

V1.3 extends the unified runtime with persisted data-governance evidence and
complete job-lifecycle contracts. Supported model operations remain an
inspectable adapter runtime rather than a set of duplicated frontend/API lists.
The Studio asks the FastAPI
boundary which trusted adapters are available for the confirmed task, which
parameters they actually accept, and which XAI or structural routes are
applicable. The core owns data roles, train-only preprocessing, artifacts and
evidence; adapters receive bounded TRAIN/VALIDATION computation requests only.
Unsupported operations are rejected with typed capability errors.

Trusted installed integrations are discovered only at startup through frozen
model, explainer, validator and execution-backend entry-point categories. Each
integration must provide a validated descriptor and complete matching adapter
contract; arbitrary uploaded code, undeclared modules and silent fallback
adapters are not execution paths. The core persists split contracts,
train-only transformation contracts and leakage-audit evidence through reopen,
lineage, Assurance and verification bundles.

The current implementation state is tracked in
[текущий статус и установка](00_START_RU.md). It changes product runtime and QA
infrastructure only; it does not revise a frozen research protocol, result or
scientific claim.
The corresponding [Studio action inventory](frontend/e2e/action-inventory.json)
links real controls to their persisted outcome and browser route.
## Historical release and frozen research status

- **Frozen product checkpoint:** RuFLEX V1.0.1 (current development: V1.4 Alpha).
- **Product reference commit:** `8bbd46b2a349db88b98f8cbbbe95e18650c17569`.
  This identifies the inspected V1.0.1 product state; later documentation-only
  commits do not change its product subject or frozen research artifacts.
- **Stability Lab:** RC1 is complete; RC2 is complete and strengthens RC1 with
  explicit selected-run agreement and raw-threshold provenance.
- **Frozen studies:** Study 01 and Study 02 R2 are completed within their
  declared scopes. Their allowed and forbidden claims remain part of the
  corresponding research records.
- **A01:** its confirmatory final result is frozen. It is not a pre-freeze
  plan: 300 fixed fits across 15 dataset/model cells yielded one
  `SUPPORTS_H3`, one `CONTRADICTS_H3`, and 13 `INCONCLUSIVE` H3 outcomes.

For the V1.0.1 reference passport and links to its frozen evidence, see
[the historical product state](docs/CURRENT_STATE.md). Current product development is tracked
in the startup guide linked above; these changes do not revise frozen studies.

## The position

Most model workflows end with a trained artifact and a chart. RuFLEX treats a
model result as a network of independently inspectable objects:

```text
DatasetContract
  └─ train-only preprocessing ── TrainingRun ── Validation Evaluation
                                      │                 │
                                      │                 ├─ calibration / threshold / review policy
                                      │                 ├─ post-hoc explanation / checks
                                      │                 └─ Stability Lab evidence
                                      │
                                      ├─ exact FIS revision / trace where applicable
                                      └─ Lineage ── AssuranceCase ── VerificationBundle
```

The implementation is deliberately local and object-centred:

```text
React + TypeScript Studio
            │
            ▼
FastAPI application boundary
            │
            ▼
Canonical persisted Python domain objects
```

The Studio is the product surface. The API, read-only SDK and exported bundle
all expose the same persisted evidence rather than parallel, incompatible
representations.

## What a user can do today

- Confirm a CSV/XLSX `DatasetContract` with explicit target, roles, row
  identity, source artifact and audit evidence.
- Design and revise Type-1 Mamdani or Sugeno FIS models; import/export the
  supported MATLAB `.fis` subset with source-artifact provenance.
- Run real FlatNeuroFuzzy/ANFIS, MLP, logistic/linear, Decision Tree, Random Forest
  and Gradient Boosting training, each bound to an immutable train-only
  preprocessing artifact.
- Persist validation evaluations, raw operating curves, calibration evidence,
  class thresholds and selective `ACCEPT`/`REVIEW` policies without opening the
  final test early.
- Run fixed-split multi-seed Studies and inspect aggregate variability,
  case-level agreement, high-confidence instability and a frozen
  validation-derived Stability Gate.
- Keep exact fuzzy execution traces separate from post-hoc attribution; create
  compatible Occlusion, Integrated Gradients, GradientSHAP, permutation SHAP
  and TreeSHAP evidence with explicit applicability and replay checks.
- Declare scope, inspect slices, execute revision-bound BehaviorSpecs, inspect
  finite Decision Tree paths, and record TRAIN-only expert FIS correction.
- Follow all of this through Lineage, independent AssuranceCase gates and a
  portable, inspection-first VerificationBundle.

## Scientific and operational boundaries

RuFLEX encodes workflow boundaries instead of relying on an informal promise:

```text
TRAIN       fits preprocessing and model parameters
VALIDATION  selects models, thresholds, calibration and review policies
TEST        remains closed until an already frozen policy is applied once
```

Key safeguards are concrete rather than rhetorical:

- content-addressed data, model and preprocessing artifacts are verified with
  their metadata receipts on reopen;
- FIS revisions, imported source artifacts, explanation contracts and
  explanation checks fail integrity inspection when their persisted bindings
  are malformed or detached;
- a final-test evaluation binds the exact frozen policy identities and blocks
  post-unlock training, threshold/policy fitting and retuning;
- Stability Lab distinguishes `TRAINING_VARIABILITY`, `SPLIT_VARIABILITY` and
  `COMBINED_VARIABILITY`. Only a fixed split supports fully matched
  case-level agreement and HCIR; the other modes are labelled rather than
  silently interpreted as isolated training randomness;
- post-hoc attribution is never labelled as an exact computation trace or
  causal proof;
- AssuranceCase presents separate evidence gates, assumptions, limitations and
  risks — never a scalar “trust score”.

## Research status

RuFLEX currently hosts three related, but distinct, research directions:

- **Exact fuzzy computation and trace reconstruction:** declared fuzzy
  semantics can be reconstructed and inspected where the product route supports
  an exact trace.
- **Validation–final-test artifact separation:** persisted objects and product
  interfaces are tested for the declared boundary; this is not a universal
  leakage detector or a certification claim.
- **Stability-aware selective review:** repeated fixed-split fits make selected
  prediction support, dispersion and review decisions measurable with
  validation-derived criteria.

A01 is the frozen confirmatory study for the third direction. Its 300 fixed
fits cover 15 dataset/model cells. One cell favoured the frozen stability-aware
review policy over its validation-matched confidence-only comparator, one
favoured the comparator, and 13 were inconclusive. This is model- and
data-dependent evidence, not a claim that RuFLEX universally reduces risk.

## Product evidence, not a slide deck

Historical product screenshots and receipts belong to their original revisions and are retained in this full integration checkout. The original executable capture routes remain in `frontend/e2e/product-evidence-capture.spec.ts` and `frontend/e2e/stability-lab.spec.ts`. The original V1.4 Alpha browser evidence is available in [CI run 47548408260](https://github.com/fims9000/RuFLEX/actions/runs/47548408260), including the FIS layout and native editing diagnostics. Historical evidence and the original Alpha evidence do not qualify subsequent code changes.

## Windows: получить проверенную копию исходников

Используйте короткий новый каталог, например `C:\Projects\RuFLEX`. Не
клонируйте поверх существующей программы или пользовательских проектов.
Для локальной передачи исходников (PowerShell, обычные права):

```powershell
$Source = 'C:\Projects\RuFLEX-QA-MVP'  # либо предоставленный адрес Git
$Target = 'C:\Projects\RuFLEX'
$Revision = 'ВСТАВЬТЕ_ПРОВЕРЕННЫЙ_ПОЛНЫЙ_SHA'
git clone --no-checkout --no-hardlinks --config core.longpaths=true --config core.autocrlf=false $Source $Target
if ($LASTEXITCODE -ne 0) { throw 'Не удалось получить исходники' }
git -C $Target checkout --detach $Revision
if ($LASTEXITCODE -ne 0) { throw 'Checkout завершился ошибкой' }
git -C $Target status --short
git -C $Target ls-files --deleted
```

В двух последних командах не должно быть записей. `core.longpaths` и
`core.autocrlf` задаются только для новой копии до checkout. Не меняйте
глобальные настройки Git, реестр или frozen-файлы, чтобы исправить длинные
пути. На Windows 11 проверка `bf21d6c` не воспроизвела прежние ложные
удаления; обе диагностические копии сохранили 2448 tracked-файлов и 68
защищённых файлов A01. Короткий корень и локальная настройка остаются
рекомендуемыми условиями.

## Run the Studio

For the Russian human-facing workflow, see [Studio quick start](docs/STUDIO_QUICK_START_RU.md).
For initialization before training, editing trained native parameters, and
continuation from saved weights, see [native model workflow](docs/product/NATIVE_MODEL_WORKFLOW_RU.md).
For a complete saved teaching project and its reproducible capture route, see
[local Golden Route demonstration](docs/product/LOCAL_GOLDEN_DEMO_RU.md).
The [Russian walkthrough](docs/product/DEMO_WALKTHROUGH_RU.md) gives a short
presentation route. [Fresh Windows installation QA](docs/qa/CLEAN_INSTALL_WINDOWS_QA.md)
records the verified installation and reopen checks.
The scoped release-hardening record and remaining limitations are maintained in
[release-candidate QA](docs/qa/V1_3_RELEASE_CANDIDATE_HARDENING.md).

RuFLEX requires Python 3.11+ and Node.js for the Studio. Use a supported Node.js version. Node.js 26.12.0 was tested historically;
Windows stabilization uses Node.js 24.22.1 and npm 11.19.1. The complete frontend toolchain
declares Node 22.22.2+ within 22.x, 24.15+ within 24.x, or 26+; older Node
versions do not satisfy the installed test-tool dependencies.

```bash
python -m venv .venv
.venv/bin/python -m pip install -U pip
.venv/bin/python -m pip install -e '.[dev,studio]'
cd frontend
npm ci
cd ..
./scripts/run_studio.sh
```

### Нативная установка и запуск Windows

Для экспериментальной Windows-поставки V1.4 Alpha используйте [00_START_RU.md](00_START_RU.md) и `INSTALL.cmd`. Это установочная копия исходников, а не готовый EXE. Чистая Windows-установка, визуальная приёмка и npm security gate не подтверждены. Сохраните прежнюю проверенную копию.

Из нового каталога RuFLEX в обычном PowerShell (без администратора).
Предварительно установите штатный Git, Python 3.11+ и поддерживаемый Node.js
с npm. Для проверяемой Windows-среды STABILIZATION-03 использует Python
3.13.12, Node.js 24.22.1 и npm 11.19.1. Следующие команды **скачивают**
проектные зависимости (в том числе крупные ML-библиотеки):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,studio]"
.\.venv\Scripts\python.exe -m pip check
Push-Location frontend
npm ci
Pop-Location
```

Не копируйте `.venv` или `node_modules` из другой копии. `npm ci` использует
`frontend/package-lock.json`; Python-версии в `pyproject.toml` заданы
диапазонами, а не полным lock-файлом. Для точного воспроизведения проверенной
среды используйте зафиксированные в её QA-отчёте версии и источник
PyTorch CPU. Установка и тестирование в новой копии не должны изменять
существующие проекты и их данные.

Для браузерных тестов (дополнительная загрузка Chromium, не нужна
обычному пользователю Studio):

```powershell
$env:PLAYWRIGHT_BROWSERS_PATH = (Join-Path (Get-Location) '.playwright-browsers')
Push-Location frontend
.\node_modules\.bin\playwright.cmd install chromium
Pop-Location
```

После установки дважды щёлкните корневой `START.cmd` (или запустите
`.\START.cmd`). Дождитесь сообщения `RuFLEX Studio is ready`, откройте
http://127.0.0.1:5173/. API: http://127.0.0.1:8010/api/health.
Порты должны быть свободны; запуск не завершает чужие процессы и не
устанавливает пакеты. По умолчанию интерфейс русский. Для остановки
дождитесь окончания сохранения/вычисления и нажмите Enter или Ctrl-C
в окне запуска. На Windows принадлежащие запуску службы и их дочерние
процессы освобождаются через существующий механизм Windows Job Object;
это не обещание завершить активную вычислительную операцию.

Переменные `RUFLEX_PYTHON`, `RUFLEX_API_PORT` и `RUFLEX_STUDIO_PORT`
поддерживаются, как в Linux. Журналы запуска сохраняются в отдельной
временной папке, указанной в консоли.

Alternative launcher from PR #11: `.\.venv\Scripts\python.exe scripts/run_studio.py` (also usable on Linux/macOS). See [Windows startup and checks](docs/qa/WINDOWS_BROWSER_TESTS.md).

### Linux

After installing the Python and frontend dependencies, the simplest local
start is one command from the repository root:

```bash
./scripts/run_studio.sh
```

The launcher binds both services to `127.0.0.1`, checks that their ports are
free, prints actionable errors when prerequisites are missing, and stops only
the child processes it started when you press Ctrl-C. It never installs
packages implicitly. Defaults are API port `8010` and Studio port `5173`; set
`RUFLEX_PYTHON`, `RUFLEX_API_PORT` or `RUFLEX_STUDIO_PORT` to override them.
The API permits browser requests only from the built-in local Studio ports and
the selected `RUFLEX_STUDIO_PORT`; changing that port does not open CORS to
other hosts.

You can also run the two services in separate terminals. Start the API from
the repository root:

```bash
PYTHONPATH=src .venv/bin/python -m uvicorn ruflex.api.main:app --host 127.0.0.1 --port 8010
```

In another terminal:

```bash
cd frontend
npm ci
VITE_RUFLEX_API_URL=http://127.0.0.1:8010 npm run dev
```

Open the Vite address shown in the terminal (normally
`http://127.0.0.1:5173`).

## Verify the product route

```bash
# backend
PYTHONPATH=src .venv/bin/python -m pytest -q
PYTHONPATH=src .venv/bin/python -m compileall -q src

# Studio
cd frontend
npm test
npm run build
npm run build-storybook
PLAYWRIGHT_BROWSERS_PATH=../.playwright-browsers npx playwright test
```

For a fresh tracked-source handoff, use `git archive`; the release QA receipts
and source archives intentionally exclude local project stores, model binaries,
raw datasets, credentials and caches.

```bash
./scripts/verify_source_archive.sh
```
## Reproducibility

Protocols, frozen configurations, result artifacts and limitations are retained
under `research/`; product evidence and technical notes live under `docs/`.
The V1.0.1 tracked-source checkpoint is
`RuFLEX_PRODUCT_V1_0_1_SOURCE_8bbd46b.zip` with SHA-256
`382e06f3aab0689269498b14bf8496bf15dabeac62bbe691c5aef323ab0cd28c`.

Stability Lab RC1 and RC2 are historical release checkpoints, not separate
products. Their receipts document the state at their respective freezes; the
current product status is maintained in this README and
[текущий статус и установка](00_START_RU.md).

## Read-only Python access

The SDK is an inspection boundary, not a hidden mutation path:

```python
from ruflex.sdk import open_studio_project

project = open_studio_project("/path/to/project")
print(project.dataset_contract())
print(project.training_runs())
print(project.lineage())
print(project.stability_analyses())
```

See [Python access](docs/PYTHON_ACCESS.md) for the available persisted objects.

## Repository guide

```text
frontend/    React/TypeScript RuFLEX Studio
src/ruflex/  canonical domain, application services, FastAPI and SDK
src/ruanfis/ vendored deep neuro-fuzzy backend
tests/       product, persistence, integrity and browser-route tests
docs/product/ product evidence, demonstration and technical notes
research/    protocols, frozen configurations, result artifacts and limitations
```

`src/ruanfis` is a vendored backend boundary. RuFLEX owns the project model,
persistence, workflow, Studio, evidence semantics and verification paths around
it. Older toolbox, Streamlit-oriented and article-oriented material is retained
only for compatibility or historical research context; it is not the Product
V1 entrypoint.

## Product and research

Product and research are distinct layers of the same RuFLEX platform, not
separate projects. Product capabilities provide the persisted environment in
which studies run; frozen studies provide empirical evidence within a declared
scope. A study does not make a product feature exist, and a product feature
does not establish an empirical claim by itself.

## License

See [LICENSE](LICENSE).
