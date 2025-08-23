***Нейронка для определения эмоций по сообщению***


Прежде чем работать с моделью нужно создать виртуальное окружение

```bash
py -3.12 -m venv .venv
```

Дальше активировать это окружение и установить зависимости
```bash
$ .\.venv\Scripts\Activate.ps1 # для Windows
$ source ve/bin/activate # для Ubuntu

(.venv) $ pip install --no-cache-dir --force-reinstall -r requirements.txt


python main.py --mode lm --batch 2048 --ctx 5 --save_to artifacts\rasa1_lm_1.0.0.pt
python chat_with_rasa.py --ckpt artifacts\rasa1_lm_1.0.0.pt --max_new 40 --top_k 30

```

