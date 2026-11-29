# Проверка Studio в Windows

## Запуск для работы

После установки зависимостей из корня репозитория выполните:

```powershell
.\.venv\Scripts\python.exe scripts/run_studio.py
```

После сообщения готовности откройте `http://127.0.0.1:5173/`. Остановка —
Ctrl-C в том же терминале. При сбое одного сервиса второй останавливается.
Проверка готовности допускает до 60 секунд для первого старта API.

Порты и окружение можно выбрать перед запуском:

```powershell
$env:RUFLEX_API_PORT = '8021'
$env:RUFLEX_STUDIO_PORT = '5181'
# Необязательно, если зависимости установлены в .venv:
$env:RUFLEX_PYTHON = (Resolve-Path '.venv/Scripts/python.exe').Path
.\.venv\Scripts\python.exe scripts/run_studio.py
```

Если порт занят, закройте прежний экземпляр Studio или выберите другой порт.
При сообщении об отсутствии Python-пакетов повторите установку
`.\.venv\Scripts\python.exe -m pip install -e '.[dev,studio]'`.
При отсутствии frontend-зависимостей выполните `npm.cmd ci` в `frontend`.

## Браузерные проверки

Из корня репозитория создайте Python-окружение и установите зависимости.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[dev,studio]'
Set-Location frontend
npm.cmd ci
npx.cmd playwright install chromium
```

Запустите проверку учебного проекта, XLSX и методов объяснения.

```powershell
$env:VITE_RUFLEX_UI_LANG = 'ru'
npx.cmd playwright test practice-project-full-route dataset-library-history model-user-matrix --grep 'practice template|real TreeSHAP|uploaded XLSX'
```

Playwright самостоятельно запускает API на 8010 и Studio на 5174, затем
останавливает созданные им процессы. Эти порты должны быть свободны.
Конфигурация выбирает `.venv/Scripts/python.exe` и передаёт тот же Python
генераторам XLSX. Для другого окружения задайте `RUFLEX_PYTHON`.

Для установленного Chrome можно явно указать исполняемый файл.

```powershell
$env:PLAYWRIGHT_CHROMIUM_EXECUTABLE = 'C:\Program Files\Google\Chrome\Application\chrome.exe'
```

Studio и хранилище артефактов используют расширенные пути Windows.
Регрессионные проверки описаны в `WINDOWS_LONG_PATHS_QA.md`. При запуске
Python-тестов удобна короткая временная папка, поскольку тесты также напрямую
читают и изменяют файлы через обычные пути. Создание символических ссылок
требует соответствующих прав Windows.

Графические эталоны из Linux не подтверждают визуальную идентичность Windows.
Отсутствующий эталон Windows нужно проверить отдельно перед его добавлением.
