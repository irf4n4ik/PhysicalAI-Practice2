# Воспроизведение

Стартовый проект курса: [SourceCraft](https://git.sourcecraft.dev/practicum/ap-physicalai-1). Ревизия: `70ea0fe0e039846126bd0f87f38738b710a0d515`. Склонируйте проект отдельно. Для доступа к стартовому проекту может понадобиться аккаунт курса.

Проверенная среда: Ubuntu в WSL, RTX 3060 12 ГБ, PyTorch 2.8.0+cu128, JAX 0.6.2 с CUDA 12, MuJoCo/MJX 3.5.0, Playground 0.1.0, RSL-RL 5.0.1 и TensorBoard. Запускайте команды из этой папки проекта; используйте Python с установленными зависимостями.

```bash
git clone https://git.sourcecraft.dev/practicum/ap-physicalai-1.git
git -C ap-physicalai-1 checkout 70ea0fe0e039846126bd0f87f38738b710a0d515
bash reproduce/experiments.sh ./ap-physicalai-1
```

Скрипт сохраняет новые прогоны в `ap-physicalai-1/logs/`, не перезаписывая существующие результаты. Если нужен другой Python, задайте `PYTHON_BIN`.

Чтобы перепроверить базовый чекпойнт без дообучения и не менять приложенные таблицы:

```bash
ROOT="$PWD"
mkdir -p "$ROOT/local-evaluation"
cd ap-physicalai-1
JAX_PLATFORMS=cpu PYTHONPATH="$PWD" python "$ROOT/reproduce/evaluate.py" \
  "$ROOT/results/win4096_baseline/model_1000.pt" \
  --output-dir "$ROOT/local-evaluation"
```

Контрольный запуск использует исходные веса награды и seed 42–51. Журналы TensorBoard не требуются для оценки поведения ранее сохранённой модели.
