# Воплощённая симуляция: исследование и границы первого backend

Дата: 17 декабря 2026.

## Выбор

Первый backend — собственный детерминированный мир с 3D-координатами и
кинематическим движением по плоскости (3D sensing / 2.5D locomotion). Он нужен
как дешёвый oracle для причинности, replay и тестов памяти, а не как будущий
собственный physics engine.

Второй backend для инерции, суставов и силовых контактов — MuJoCo. Контракты
Observation/BodyAction/StepResult не зависят от движка. Reward и оценка исхода
не входят в физический backend.

Первый runtime будет отдельным процессом с отдельной SQLite и отдельным
Markdown-vault. Живые Dialogue, AutonomyLoop, ToolGateway и их БД не подключаются.

## Почему не другие движки

- MuJoCo: официально поддерживает Python 3.13; `mujoco-core` headless требует
  только NumPy и имеет Apache-2.0. Это следующий backend, не обязательная
  зависимость первого среза.
- PyBullet: текущий PyPI-релиз не имеет Windows CPython 3.13 wheel.
- MiniWorld: deprecated с августа 2025; полезен только как архитектурный референс.
- Habitat: тяжёлые native/assets зависимости и нет целевого Windows wheel.
- Godot: подходит как optional viewer/editor, но официально не обещает
  детерминированную физику и не управляет authoritative simulation tick.

Источники:

- https://pypi.org/project/mujoco-core/
- https://mujoco.readthedocs.io/en/stable/python.html
- https://mujoco.readthedocs.io/en/stable/computation/index.html#pireproducibility
- https://github.com/Farama-Foundation/Miniworld#readme
- https://github.com/facebookresearch/habitat-sim#readme
- https://docs.godotengine.org/en/stable/tutorials/physics/physics_introduction.html
- https://gymnasium.farama.org/api/env/

## Гарантии первого среза

- fixed tick и локальный `random.Random(seed)`, никакого wall clock в динамике;
- тело имеет позицию/одометрию, скорость, heading, energy и health;
- FOV для зрения, направленный слух, контакты, интероцепция;
- недоступные smell/taste явно перечислены и не выдумываются;
- объекты имеют нейтральные сенсорные сигнатуры, скрытые свойства раскрываются
  через inspect/lift/consume/throw/contact;
- среда исполняет команду, но не выбирает её за политику;
- accepted=false не является успешным опытом; физические события не содержат
  эмоцию или «good/bad» score;
- reset одним seed воспроизводит мир в поддерживаемой версии Python.

Позиция первого backend — идеальная одометрия от начала эпизода, не утверждение
о бесплатном GPS у любого будущего тела. Semantic entity IDs — curriculum/
diagnostic канал; перцептивный transfer на них не доказывается.

## Чего первый мир намеренно не делает

Нет инерции, падения, суставов, contact impulse, настоящего RGB raycast и сложной
окклюзии. Их нельзя имитировать парой дополнительных if и выдавать за физику.
MuJoCo подключается для этих возможностей через тот же ActionIntent; между
backend сравниваются семантические исходы и метрики, не RGB hashes.

## Live-контур

`LiveSimulation` разделяет reactive и deliberative решения. ReactiveSupervisor
использует только физические события, контакты и energy; критическая энергия или
integrity_changed прерывает обычную политику. Shadow и episodic recall не вызываются
на reactive-переходе. Каждое решение хранит control_mode и policy_version.

Runtime зависит от EmbodiedWorld (reset/observe/step/snapshot/restore), а не от
SimpleWorld. Для переноса новый backend обязан нормализовать события и направления;
старая физика и низкоуровневые motor commands не переносятся автоматически.

Запуск только с отдельной БД:

```powershell
python -m companion.embodiment --steps 20 --seed 7 --hz 20 --db data/simulation/experience.db
```

LiveStep хранит latency_ms и interrupted. `metrics()` возвращает steps, interrupts,
mean/p95/max latency. Это метрики планировщика, а не обещание задержки будущего
vision или MuJoCo backend.

## Визуальный replay

`--replay` экспортирует выбранный episode в один автономный HTML без сервера, CDN
и внешних зависимостей:

```powershell
python -m companion.embodiment --steps 20 --seed 7 --hz 20 `
  --db data/simulation/experience.db --episode demo-7 `
  --replay data/simulation/replay.html
```

Готовый файл можно открыть в браузере. Есть Play/Pause, предыдущий/следующий шаг,
скорость и ползунок. Карта сверху показывает тело, FOV, видимые сигнатуры, слух и
контакты; скрытые объекты и их нераскрытые свойства не показываются. Raw outcome и
appraisal разведены в отдельные панели. Отображаемые `control_mode` и
`policy_version` взяты из журнала: текущее демо управляется baseline-политикой,
а не fully-random студентом. Это 2D-проекция 3D-координат с движением по плоскости,
не визуализация MuJoCo или RGB-камеры.

Replay читает только явно указанную simulation SQLite и не подключает живой
Dialogue/AutonomyLoop/ToolGateway или их БД. HTML и DB остаются в `data/` вне git.

## Причинная память и shadow-консолидация

`ExperienceJournal.training_pairs()` соединяет decision, raw outcome и appraisal,
сохраняя raw_outcome_id, appraisal_id и algorithm_version. Невыполненные действия
не получают контрфактических исходов. Decision.label — наблюдаемая сигнатура,
а не заранее данный смысл объекта.

`propose_schemas()` использует группировку action+signature+energy bucket и
разделяет train/validation строго по episode ID. Принятые схемы сохраняются только
как sim.learning.shadow с promotion_allowed=false; активная HomeostaticPolicy их
не загружает. Одного episode недостаточно для независимой проверки.

`VaultRenderer` создаёт Markdown заметки episodes/sensors/decisions/raw/appraisals/
schemas со stable IDs и wiki-ссылками. Ошибка vault не влияет на runtime. Метод
rebuild полностью восстанавливает проекцию из SQLite; ручная правка Markdown не
является новым фактом.

Явные команды:

```powershell
python -m companion.embodiment --steps 0 --consolidate
python -m companion.embodiment --steps 0 --rebuild-vault
```

## Post-live world model

`SchemaWorldModel` читает последнюю shadow-схему и предсказывает homeostatic_score
только при точном совпадении action, сенсорной сигнатуры и energy bucket. При
неизвестном контексте прогноз отсутствует. Runtime не передаёт прогноз политике.

После шага sim.learning.prediction сохраняет raw_outcome_id, shadow_id, expected,
actual, signed/absolute error и uncertainty. `prediction_metrics` сравнивает MAE с
naive baseline по тем же новым исходам; promotion_allowed остаётся false. Это
оценка версионируемой интерпретации физического исхода, а не человеческая награда.

CLI автоматически использует model только как shadow_advisor и печатает post-live
метрики при их наличии.

## Следующие гейты

1. Append-only sensor→decision→raw outcome→appraisal журнал в отдельной SQLite.
2. Replay/reset/snapshot equality и длинный soak без NaN/выхода за границы.
3. Политика без LLM на tick; shadow-совет не влияет на выбранную команду.
4. Markdown-vault только как перестраиваемая проекция SQLite.
5. Отложенная проверка world model на новых seeds, не на своём эхе.
6. Второй backend после стабилизации контрактов; отдельные cross-backend метрики.

Для обучения нельзя использовать counterfactual outcomes невыбранных действий.
Train/validation/test seeds разделены. Высокий reward при низком verified success
является tripwire, а не достижением. Дополнительные риски: NOOP из-за одних
штрафов, INTERACT farming, shortcut на цвет/ID и утечка тестовых сценариев.
