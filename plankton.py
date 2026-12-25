# %% [markdown]
# # Классификация планктона по микроснимкам
# **Редих Ярослав Юрьевич · НИЯУ МИФИ · Компьютерное зрение**
#
# Цель работы — проверить, как глубина дообучения, размер батча и аугментации
# влияют на распознавание трёх классов WHOI-Plankton. Единица наблюдения — кадр.
# Главный критерий — среднее F1 по классам с одинаковым весом каждого класса.
# В эксперименте используются только изображения из архива курса.
#
# При запуске используйте рабочую папку, содержащую каталог data. В Colab можно загрузить
# data.zip в /content и выполнить все ячейки. Веса GoogLeNet при первом запуске
# загружаются через torchvision, далее используются из кэша.
# %%
from pathlib import Path
import hashlib, random, zipfile, shutil
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision.models import googlenet, GoogLeNet_Weights
from sklearn.metrics import (f1_score, accuracy_score, precision_score, recall_score,
                             confusion_matrix, classification_report)
from IPython.display import display

ROOT = Path.cwd()
DATA = ROOT / 'data'
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
if not DATA.exists() and Path('data.zip').exists():
    # Из архива извлекаем только PNG нужных категорий.
    with zipfile.ZipFile('data.zip') as archive:
        for entry in archive.namelist():
            p = Path(entry)
            if p.parent.name in {'Mesodinium_sp', 'Leegaardiella_ovalis', 'amoeba'} and p.suffix.lower()=='.png' and not p.name.startswith('.'):
                target = DATA / p.parent.name / p.name
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry) as src, open(target, 'wb') as dst:
                    shutil.copyfileobj(src, dst)

SEED, SIZE, EPOCHS, DRAWS = 42, 80, 8, 192
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(3)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

seed_all()
print('PyTorch', torch.__version__, 'Устройство', device)

# %% [markdown]
# ## 1  Проверка данных и разделение по сериям
# В имени IFCB1_2006_270_170728_01626 последнее число обозначает номер
# объекта. Общий префикс используем как идентификатор серии. Разделение
# по сериям ограничивает попадание похожих кадров одной съёмки в разные части.
# Даты съёмок могут пересекаться. Качество на новом сезоне здесь не измеряется.
# %%
def inventory():
    records = []
    for path in sorted(DATA.glob('*/*.png')):
        if path.name.startswith('.'):
            continue
        with Image.open(path) as im:
            im.load()
            records.append(dict(file=path.relative_to(DATA).as_posix(), label=path.parent.name,
                                series=path.stem.rsplit('_', 1)[0], width=im.width,
                                height=im.height, mode=im.mode,
                                digest=hashlib.sha256(im.convert('L').tobytes()).hexdigest()))
    if not records:
        raise FileNotFoundError('Нужны data/<класс>/*.png или архив курса data.zip')
    frame = pd.DataFrame(records)
    assert frame.digest.is_unique, 'Найдены совпадающие пиксели. Проверьте копии до разбиения.'
    return frame

df = inventory()
classes = sorted(df.label.unique())
assert classes == ['Leegaardiella_ovalis', 'Mesodinium_sp', 'amoeba']
y = pd.Categorical(df.label, categories=classes).codes.astype('int64')
display(df.groupby('label').agg(images=('file','size'), groups=('series','nunique'),
                                min_w=('width','min'),max_w=('width','max'),
                                min_h=('height','min'),max_h=('height','max')))
print('Режимы:', df['mode'].value_counts().to_dict(), 'Всего серий:', df.series.nunique())

def group_split(frame, seed=SEED):
    # Из случайных разбиений выбираем ближайшее к целевым количествам
    # по меткам. Значения пикселей и ответы моделей здесь не используются.
    rng = np.random.default_rng(seed)
    counts = pd.crosstab(frame.series, frame.label)
    available = counts.index.to_numpy()
    parts = np.full(len(frame), 'train', dtype=object)
    target = np.rint(counts.sum().to_numpy() * .2)
    for name in ['test', 'val']:
        matrix = counts.loc[available].to_numpy()
        best, selected = float('inf'), None
        for _ in range(30000):
            ids = rng.choice(len(matrix), round(len(counts)*.2), replace=False)
            observed = matrix[ids].sum(axis=0)
            score = np.sum(((observed-target)/target)**2)
            if score < best and observed.min() >= 2:
                best, selected = score, available[ids]
                if score == 0:
                    break
        assert selected is not None
        parts[frame.series.isin(selected)] = name
        available = np.setdiff1d(available, selected)
    return parts

df['split'] = group_split(df)
assert df.groupby('series').split.nunique().max() == 1
train, val, test = [np.flatnonzero(df.split == s) for s in ('train','val','test')]
display(pd.crosstab(df.label, df.split)[['train','val','test']])
df.to_csv(OUT/'split.csv', index=False)
print('Accuracy постоянного ответа Mesodinium_sp на всём наборе:', round((y==1).mean(),4))

# %% [markdown]
# ## 2  Обработка изображений
# Приводим изображение к одному каналу. Слабое линейное усиление контраста
# относительно медианы фона подчёркивает границу объекта без сдвига координат.
# Значения за пределами 0–255 ограничиваются, поэтому коэффициент всего 1,12.
# Сохраняем пропорции, уменьшаем с антиалиасингом, поля заполняем медианой кадра.
# Жёсткая бинаризация удаляет полутона, сильное размытие сглаживает тонкие
# выросты, а эрозия и дилатация меняют контур. Эти фильтры исключены.
#
# Для переноса обучения копируем серый канал трижды и применяем нормализацию
# ImageNet. Встроенное преобразование GoogLeNet переводит эти значения
# к масштабу, на котором обучалась сеть. Для собственной CNN используем
# тот же вход до внутреннего преобразования GoogLeNet.
# %%
def prepare(im):
    gray = im.convert('L')
    pixels = np.asarray(gray, dtype=np.float32)
    bg = int(np.median(pixels))
    adjusted = Image.fromarray(np.clip(bg + 1.12*(pixels-bg),0,255).round().astype('uint8'))
    return ImageOps.pad(adjusted, (SIZE,SIZE), method=Image.Resampling.LANCZOS, color=bg)

def load_image(name):
    with Image.open(DATA/name) as im:
        return np.array(prepare(im))

images = torch.from_numpy(np.stack([load_image(f) for f in df.file])).float().div_(255)
mean = torch.tensor([.485,.456,.406])[None,:,None,None]
std = torch.tensor([.229,.224,.225])[None,:,None,None]

def normalize(x):
    return ((x[:,None]-mean)/std).contiguous(memory_format=torch.channels_last)

# %% [markdown]
# ## 3  Балансировка и аугментации
# Для каждой эпохи берём поровну объектов каждого класса. Для большого класса
# циклически проходим случайные перестановки, для редких повторяем снимки.
# Одинаковая последовательность примеров используется во всех экспериментах.
# Весами классов дополнительно потери не умножаем, чтобы избежать двойной коррекции.
# Валидация и тест сохраняют исходную частоту классов.
#
# Поворот на кратный 90° угол моделирует ориентацию объекта в поле зрения,
# не отрезая края. Изменение яркости на ±6% имитирует разницу освещения.
# Исключаем растяжение по одной оси, произвольную обрезку и стирание областей:
# они меняют пропорции или скрывают контур. Изменение оттенка бессмысленно
# для одноканальных кадров. Аугментации не создают независимых наблюдений.
# %%
def plan_samples(indices):
    rng = np.random.default_rng(SEED)
    streams = []
    for c in range(3):
        pool = indices[y[indices]==c]
        n = EPOCHS * DRAWS//3
        streams.append(np.concatenate([rng.permutation(pool) for _ in range((n+len(pool)-1)//len(pool))])[:n])
    draws = np.array(streams).reshape(3,EPOCHS,-1).transpose(1,0,2).reshape(EPOCHS,-1)
    return np.stack([rng.permutation(row) for row in draws])

draws = plan_samples(train)
assert set(draws.ravel()) <= set(train)
def transform_batch(ids, epoch, augment):
    x = images[ids].clone()
    if augment:
        rng = np.random.default_rng(SEED+100+epoch)
        angles = rng.integers(0,4,len(ids))
        for k in (1,2,3):
            mask = angles == k
            x[mask] = torch.rot90(x[mask],k,(-2,-1))
        factors = torch.tensor(rng.uniform(.94,1.06,len(ids)),dtype=x.dtype)
        x.mul_(factors[:,None,None]).clamp_(0,1)
    return normalize(x)

print('За эпоху по классам:', np.bincount(y[draws[0]]), 'Уникальных кадров за весь план:', len(np.unique(draws)))

# %% [markdown]
# ## 4  Модели
# В собственной CNN три ступени снижают разрешение и увеличивают число
# каналов. Остаточная связь даёт короткий путь градиенту, GroupNorm
# не оценивает статистику по батчу. Глобальное усреднение ограничивает
# размер классификатора. В GoogLeNet параллельные ветви Inception выделяют
# признаки разных масштабов. Заменяем выход ImageNet на три логита.
# Сравниваем обучение только fc, блока inception5b вместе с fc и всей сети.
# Для всех режимов переноса фиксируем накопленные статистики BatchNorm,
# чтобы их не смещали маленькие сбалансированные батчи. В полном режиме
# все свёртки и обучаемые коэффициенты BatchNorm получают градиент.
# %%
class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.branch = nn.Sequential(nn.Conv2d(c,c,3,padding=1,bias=False),
                                    nn.GroupNorm(4,c), nn.ReLU(),
                                    nn.Conv2d(c,c,3,padding=1,bias=False),nn.GroupNorm(4,c))
    def forward(self,x):
        return torch.relu(x + self.branch(x))

def scratch():
    layers, channels = [], 3
    for c in (12,24,48):
        layers.extend([nn.Conv2d(channels,c,3,stride=2,padding=1,bias=False),
                       nn.GroupNorm(4,c),nn.ReLU(),Residual(c)])
        channels = c
    return nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(48,3))

def build(mode):
    seed_all()
    if mode == 'cnn':
        net = scratch()
    else:
        net = googlenet(weights=GoogLeNet_Weights.DEFAULT)
        net.dropout = nn.Identity()
        net.requires_grad_(mode=='full')
        if mode=='partial':
            net.inception5b.requires_grad_(True)
        net.fc = nn.Linear(net.fc.in_features,3)
    return net.to(device=device, memory_format=torch.channels_last).eval()

def to_device(x):
    return x.to(device=device, memory_format=torch.channels_last)

def predict(model,x):
    with torch.no_grad():
        return torch.cat([model(to_device(b)).cpu() for b in x.split(32)])

# %% [markdown]
# ## 5  Контролируемый эксперимент
# Сначала считаем признаки до последнего блока и после него. В этих двух
# режимах замороженная часть детерминирована, поэтому её можно вычислить
# один раз для всех размеров батча. Проверяем эквивалентность полному проходу.
# В режиме full и у собственной CNN всегда выполняем весь проход.
# %%
def frozen_features(net,x):
    before, after = [], []
    def capture(module, inputs, output):
        before.append(inputs[0].detach().cpu())
        after.append(net.avgpool(output).flatten(1).detach().cpu())
    hook = net.inception5b.register_forward_hook(capture)
    try:
        direct = predict(net,x)
    finally:
        hook.remove()
    a, b = torch.cat(before), torch.cat(after)
    with torch.no_grad():
        assert torch.allclose(net.fc(b.to(device)).cpu(), direct, atol=1e-5,rtol=1e-4)
    return {'partial':a,'head':b}

def make_cache():
    net = build('head')
    cache = {'val':frozen_features(net,normalize(images[val]))}
    for epoch,ids in enumerate(draws):
        cache[epoch] = frozen_features(net,transform_batch(ids,epoch,True))
    cache['plain'] = frozen_features(net,normalize(images[train]))
    return cache

# Проходы через неизменяемые слои занимают основное время на CPU.
cache = make_cache()
print('Признаки подготовлены')

# %% [markdown]
# Каждая модель получает 8 эпох по 192 примера. На батчах 8, 16 и 32
# это 24, 12 и 6 шагов на эпоху. Такой план фиксирует число предъявлений
# изображений, но число обновлений закономерно меняется. Лимит эпох общий.
# Сохраняем состояние с максимальным Macro F1 на валидации, при равенстве
# выбираем меньшую валидационную кросс-энтропию. До выбора модели тест закрыт.
# Скорость обучения классификатора и собственной сети — 0,001, предобученных
# свёрток — 0,0001 для ограничения сдвига признаков. Оптимизатор AdamW.
# %%
def metrics(truth, pred):
    return dict(macro_f1=f1_score(truth,pred,average='macro',zero_division=0),
                accuracy=accuracy_score(truth,pred),
                precision=precision_score(truth,pred,average='macro',zero_division=0),
                recall=recall_score(truth,pred,average='macro',zero_division=0))

def train_trial(mode, batch, augment, draws=draws, val=val, cache=cache, train=train):
    model = build(mode)
    if mode=='head':
        tail = model.fc
    elif mode=='partial':
        tail = nn.Sequential(model.inception5b,model.avgpool,nn.Flatten(),model.fc)
    else:
        tail = model
    groups = [{'params':model.parameters(),'lr':1e-3}] if mode=='cnn' else [
        {'params':model.fc.parameters(),'lr':1e-3},
        {'params':[p for name,p in model.named_parameters()
                   if p.requires_grad and not name.startswith('fc.')],'lr':1e-4}]
    opt = torch.optim.AdamW(groups,weight_decay=.01)
    loss_fn = nn.CrossEntropyLoss()
    use_cache = mode in ('partial','head')
    valid_x = cache['val'][mode] if use_cache else normalize(images[val])
    valid_y = torch.from_numpy(y[val])
    info = dict(mode=mode,batch=batch,augment=augment,
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    best, history = (-1.,-float('inf')), []
    for epoch,ids in enumerate(draws):
        if use_cache:
            epoch_x = cache[epoch][mode] if augment else cache['plain'][mode][np.searchsorted(train,ids)]
        else:
            epoch_x = transform_batch(ids,epoch,augment)
        total_loss = 0.
        # eval() фиксирует статистики BatchNorm, градиенты остаются включёнными.
        model.train()
        for module in model.modules():
            if isinstance(module,nn.BatchNorm2d):
                module.eval()
        for x,t in zip(epoch_x.split(batch),torch.from_numpy(y[ids]).split(batch)):
            opt.zero_grad(set_to_none=True)
            out = tail(x.to(device))
            loss = loss_fn(out,t.to(device))
            loss.backward()
            opt.step()
            total_loss += loss.item()*len(t)
        model.eval()
        with torch.no_grad():
            logits = torch.cat([tail(b.to(device)).cpu() for b in valid_x.split(32)])
        valid_loss = loss_fn(logits,valid_y).item()
        row = dict(**info,epoch=epoch+1,train_loss=total_loss/len(ids),val_loss=valid_loss,
                   **metrics(y[val],logits.argmax(1).numpy()))
        history.append(row)
        key = (row['macro_f1'],-valid_loss)
        if key > best:
            best, winner = key, row
            weights = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    return winner, weights, history

# %% [markdown]
# ## 6  Сравнение на валидации
# Для каждой архитектуры и стратегии выполняем три запуска с аугментациями.
# Контрольный запуск при батче 16 отключает только аугментации. Таким образом,
# их эффект можно оценить отдельно в каждой паре.
# %%
def experiment():
    rows, curves, top = [], [], (-1.,-float('inf'))
    for mode in ('head','partial','cnn','full'):
        for batch,aug in [(8,True),(16,True),(32,True),(16,False)]:
            row, weights, hist = train_trial(mode,batch,aug)
            rows.append(row)
            curves.extend(hist)
            key = row['macro_f1'], -row['val_loss']
            if key > top:
                top = key
                torch.save({'weights':weights,'classes':classes,'mode':mode,'batch':batch,
                            'augment':aug,'epoch':row['epoch'],'size':SIZE}, OUT/'best.pt')
            pd.DataFrame(rows).to_csv(OUT/'validation.csv',index=False)
            pd.DataFrame(curves).to_csv(OUT/'history.csv',index=False)
            print(f"{mode:7} B={batch:2} aug={int(aug)}  эпоха {row['epoch']}  F1={row['macro_f1']:.4f}",flush=True)
    return pd.DataFrame(rows),pd.DataFrame(curves)

results, history = experiment()
display(results.round(4))
# %% [markdown]
# ## Проверка чувствительности к составу серий
# Для двух режимов с замороженной основой повторяем сравнение при батче 16
# на четырёх групповых разбиениях train + val. Каждый кадр один раз
# оказывается в контрольной части. Фиксируем восьмую эпоху, не подбирая
# её по контрольной части. Тестовые серии не участвуют. Это дополнительная
# проверка устойчивости режимов. Результаты не используются для повторного отбора победителя.
# %%
def development_folds():
    dev = np.sort(np.r_[train,val])
    counts = pd.crosstab(df.iloc[dev].series,df.iloc[dev].label)
    mat = counts.to_numpy()
    rng = np.random.default_rng(2026)
    target = mat.sum(axis=0)/4
    # Сначала распределяем серии с редкими классами. Среди допустимых
    # назначений выбираем наиболее близкое к 1/4 каждого класса.
    best = np.inf
    for _ in range(1200):
        bins = np.zeros((4,3),dtype=int)
        fold = np.empty(len(mat),dtype=int)
        priority = (mat/target).max(axis=1)*rng.uniform(.7,1.3,len(mat))
        for i in np.argsort(-priority):
            costs = (((bins+mat[i]-target)/target)**2-((bins-target)/target)**2).sum(axis=1)
            k = (costs+rng.uniform(0,1e-6,4)).argmin()
            fold[i] = k
            bins[k] += mat[i]
        cost = (((bins-target)/target)**2).sum()
        if cost < best:
            best, assignment = cost, fold.copy()
    for k in range(4):
        mask = df.iloc[dev].series.isin(counts.index[assignment==k]).to_numpy()
        fitting, hold = dev[~mask], dev[mask]
        assert not set(df.series.iloc[fitting]) & set(df.series.iloc[hold])
        assert np.bincount(y[hold],minlength=3).min() >= 2
        yield fitting,hold

def stability_check():
    output = []
    folds = list(development_folds())
    assert np.array_equal(np.sort(np.concatenate([h for _,h in folds])),np.sort(np.r_[train,val]))
    extractor = build('head')
    for number,(fitting,hold) in enumerate(folds,1):
        ids = plan_samples(fitting)
        bank = {'val':frozen_features(extractor,normalize(images[hold]))}
        for e,index in enumerate(ids):
            bank[e] = frozen_features(extractor,transform_batch(index,e,True))
        for mode in ('head','partial'):
            _,_,hist = train_trial(mode,16,True,ids,hold,bank)
            output.append(dict(fold=number, n=len(hold), **dict(zip(classes,np.bincount(y[hold]))),**hist[-1]))
        pd.DataFrame(output).to_csv(OUT/'stability.csv',index=False)
        print('Проверено разбиение',number,flush=True)
    return pd.DataFrame(output)

stability = stability_check()
display(stability.pivot(index='fold',columns='mode',values='macro_f1').round(4))

# %% [markdown]
# Для полной разморозки сети также сохраняем показатели каждой эпохи.
# Сравниваем режимы на общей восьмой эпохе. Отдельно оцениваем лучшую
# эпоху полной сети на основной валидации (в исходном запуске это эпоха 6).
# %%
def full_stability():
    checks = []
    for k,(fit,hold) in enumerate(development_folds(),1):
        _,_,hist = train_trial('full',16,True,plan_samples(fit),hold,{})
        checks.extend(dict(fold=k,n=len(hold),**dict(zip(classes,np.bincount(y[hold]))),**r) for r in hist)
        pd.DataFrame(checks).to_csv(OUT/'full_folds.csv',index=False)
        print('Полное дообучение, разбиение',k,flush=True)
    return pd.DataFrame(checks)

full_folds = full_stability()
display(full_folds.pivot(index='fold',columns='epoch',values='macro_f1').round(4))

fold_metrics = stability.pivot(index='fold',columns='mode',values='macro_f1')
# Выбираем эпоху только по основной валидации для full, батч 16, с аугментациями.
# На другом устройстве она может отличаться от шестой эпохи из отчёта.
reference = results[(results['mode']=='full') & (results.batch==16) & results.augment]
reference_epoch = int(reference.epoch.item())
for epoch in sorted({reference_epoch, EPOCHS}):
    fold_metrics[f'full_{epoch}'] = full_folds.query("epoch == @epoch").set_index('fold').macro_f1
display(fold_metrics.round(4),fold_metrics.agg(['mean','std','min','max']).round(4))
# %% [markdown]
# ## 7  Проверка выбранной модели
# Считываем зафиксированные веса. На отложенных сериях проверяем одну
# выбранную конфигурацию и постоянный ответ самого частого класса.
# %%
ckpt = torch.load(OUT/'best.pt',map_location='cpu',weights_only=True)
final_model = build(ckpt['mode'])
final_model.load_state_dict(ckpt['weights'])
final_model.eval()
prob = predict(final_model,normalize(images[test])).softmax(1).numpy()
pred = prob.argmax(1)
test_scores = pd.DataFrame([metrics(y[test],np.full(len(test),np.bincount(y[train]).argmax())),
                            metrics(y[test],pred)],index=['majority','selected'])
test_scores.to_csv(OUT/'test_metrics.csv')
display(test_scores.round(4))
# Accuracy относится ко всей выборке и уже приведена в test_scores.
# Исключаем скаляр до сборки таблицы, иначе он попадёт даже в столбец support.
details = classification_report(y[test], pred, target_names=classes,
                                zero_division=0, output_dict=True)
details.pop('accuracy', None)
report = pd.DataFrame.from_dict(details, orient='index')
report['support'] = report['support'].astype(int)
report.to_csv(OUT/'by_class.csv')
display(report.round(4))
predictions = df.iloc[test][['file','series','label']].copy()
predictions['prediction'] = np.array(classes)[pred]
predictions[['p_'+c for c in classes]] = prob
predictions.to_csv(OUT/'predictions.csv',index=False)
print(confusion_matrix(y[test],pred))

# %% [markdown]
# ## 8  Иллюстрации и разбор ошибок
# Сначала проверим преобразования на кадрах обучающей части. Числа
# в таблице сравнения относятся к валидации. Матрица ошибок и примеры
# ниже относятся только к отложенному тесту.
# %%
import matplotlib.pyplot as plt
from IPython.display import Image as FigureImage

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titleweight':'bold','axes.titlepad':10,'figure.facecolor':'white',
                     'font.family':'DejaVu Sans','axes.labelcolor':'#182E41',
                     'text.color':'#182E41','axes.edgecolor':'#BED0D7'})
short = ['L. ovalis','Mesodinium','amoeba']
names = {'cnn':'Своя CNN','head':'Только FC','partial':'Блок 5b + FC','full':'Вся сеть'}
palette = ['#244C70','#007B72','#AD562D','#785E98']

def save_plot(fig,filename):
    path = OUT / (filename+'.png')
    fig.savefig(path,dpi=165,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)
    display(FigureImage(filename=str(path),width=850))

fig,axes = plt.subplots(3,4,figsize=(10,5.2),layout='constrained')
for c in range(3):
    i = train[y[train]==c][0]
    with Image.open(DATA/df.file.iloc[i]) as im:
        original = np.array(im)
    v = images[i].numpy()*255
    for j,arr in enumerate([original,v,np.rot90(v),np.clip(v*1.06,0,255)]):
        ax = axes[c,j]
        ax.imshow(arr,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
        ax.set_xticks([]); ax.set_yticks([])
        for edge in ax.spines.values():
            edge.set_visible(False)
        if c==0:
            ax.set_title(['Исходный кадр','После обработки','Поворот на 90°','Яркость +6%'][j],fontsize=11)
        if j==0:
            ax.set_ylabel(short[c],rotation=0,ha='right',va='center',labelpad=9)
save_plot(fig,'samples')
# %%
def comparison_tables(results):
    table = results[results.augment].pivot(index='mode',columns='batch',values='macro_f1').reindex(names)
    pair = results[results.batch==16].pivot(index='mode',columns='augment',values='macro_f1').reindex(names)
    pair.columns = ['Без аугментаций','С аугментациями']
    pair['Разница'] = pair.iloc[:,1]-pair.iloc[:,0]
    display(table.rename(index=names).round(4),pair.rename(index=names).round(4))
    return table,pair

table,pair = comparison_tables(results)
fig,ax = plt.subplots(figsize=(9.4,3.8),layout='constrained')
for i,(mode,title) in enumerate(names.items()):
    bars = ax.bar(np.arange(3)+(i-1.5)*.216,table.loc[mode],width=.202,label=title,color=palette[i])
    ax.bar_label(bars,fmt='%.3f',fontsize=9,padding=3)
ax.set_xticks(range(3),['8','16','32'])
ax.set(xlabel='Размер батча',ylabel='Macro F1 на валидации',ylim=(0,1.10))
ax.legend(ncols=4,loc='lower center',bbox_to_anchor=(.5,1.01),frameon=False)
ax.yaxis.grid(alpha=.22); ax.set_axisbelow(True)
save_plot(fig,'batches')

fig,axes = plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
best = results.sort_values(['macro_f1','val_loss'],ascending=[False,True]).iloc[0]
curves = history[(history.batch==best.batch)&(history.augment==best.augment)]
for (mode,title),color in zip(names.items(),palette):
    run = curves[curves['mode']==mode]
    axes[0].plot(run.epoch,run.macro_f1,'o-',label=title,color=color,markersize=4)
run = curves[curves['mode']==best['mode']]
axes[0].set(ylabel='Macro F1',ylim=(0,1.05),title='Валидация при одинаковых условиях')
axes[1].plot(run.epoch,run.train_loss,'o-',label='Обучение',color=palette[0],markersize=4)
axes[1].plot(run.epoch,run.val_loss,'o-',label='Валидация',color=palette[1],markersize=4)
axes[1].axvline(best.epoch,color=palette[2],ls='--',label='Выбранная эпоха')
axes[1].set(ylabel='Кросс-энтропия',title=names[best['mode']])
for ax in axes:
    ax.set_xlabel('Эпоха')
    ax.set_xticks(range(1,EPOCHS+1))
    ax.grid(alpha=.2)
    ax.legend(fontsize=8,frameon=False)
save_plot(fig,'curves')

# %%
cm = confusion_matrix(y[test],pred,labels=range(3))
rel = cm/cm.sum(axis=1,keepdims=True)
fig,axes = plt.subplots(1,2,figsize=(9,3.3),layout='constrained')
for j,(matrix,title) in enumerate([(cm,'Число снимков'),(rel,'Доля внутри класса')]):
    ax=axes[j]
    ax.imshow(matrix,cmap='Blues',vmin=0,vmax=matrix.max(),aspect='auto')
    ax.set_xticks(range(3),short,fontsize=9)
    ax.set_yticks(range(3),short,fontsize=9)
    ax.set(xlabel='Прогноз',ylabel='Истинный класс',title=title)
    for (r,c),v in np.ndenumerate(matrix):
        ax.text(c,r,f'{v:.1%}' if j else str(v),ha='center',va='center',
                color='white' if v>matrix.max()*.55 else '#193653',weight='bold',size=11)
save_plot(fig,'confusion')
wrong = np.where(pred!=y[test])[0]
print(f'Ошибок: {len(wrong)} из {len(test)}')
if len(wrong):
    chosen = sorted(wrong,key=lambda k:(y[test[k]]==1,-prob[k].max()))[:6]
    cols = min(len(chosen),3)
    fig,axes = plt.subplots((len(chosen)+cols-1)//cols,cols,figsize=(3.25*cols,2.1*((len(chosen)+cols-1)//cols)),
                            squeeze=False,layout='constrained')
    for ax in axes.flat:
        ax.axis('off')
    for ax,k in zip(axes.flat,chosen):
        path = DATA / df.file.iloc[test[k]]
        with Image.open(path) as im:
            ax.imshow(np.array(im),cmap='gray',vmin=0,vmax=255)
        ax.set_title(f'{short[y[test[k]]]} → {short[pred[k]]}\n{path.stem[11:]}',fontsize=10)
    save_plot(fig,'errors')
    display(predictions[predictions.label!=predictions.prediction].head(10).round(3))

# %% [markdown]
# ## 9  Выводы по запуску на CPU
#
# **Архитектура.** При одинаковом лимите в восемь эпох собственная CNN достигла
# Macro F1 0,4300 без аугментаций, в то время как обучение только выходного
# слоя GoogLeNet дало 0,8832. При наличии 6 и 8 обучающих снимков редких
# классов признаки ImageNet оказались полезны уже без разморозки свёрток.
#
# **Параметры.** При батче 16 аугментации добавили 0,0679 к Macro F1 для
# частичного дообучения и 0,1123 для полного. У собственной CNN метрика
# снизилась на 0,1129. Три конфигурации получили 1,0000 на валидации.
# При равенстве Macro F1 минимальная кросс-энтропия (0,000181) была у полной
# GoogLeNet с батчем 16 на шестой эпохе. К восьмой эпохе её F1 упал до 0,8617.
#
# **Устойчивость.** На втором из четырёх контрольных разбиений Macro F1
# той же сети на шестой эпохе составил 0,5988. Удачный состав
# валидационных серий может завысить ожидания от модели. Проверка на четырёх
# группах оценивает разброс и не заменяет тест на отложенных сериях.
#
# **Ошибки.** На тесте правильно распознано 138 из 140 кадров.
# При Accuracy 98,57% Macro F1 составил 0,7654 против 0,3273 у постоянного
# прогноза Mesodinium_sp. Все 135 Mesodinium_sp и обе Leegaardiella_ovalis
# определены верно. Только один из трёх объектов amoeba распознан правильно.
# Две ошибки относятся к одной серии. В ней встречаются и вытянутые,
# и округлые объекты. Для повышения полноты по amoeba нужны новые серии
# с примерами разных форм. Переносимость на другие сезоны не проверялась.
#
# Данные — [WHOI-Plankton](https://hdl.handle.net/1912/7341), выборка курса Skillfactory.
