import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from .config import TARGET, RESULTS

def analyze(train):
    out = RESULTS/'training_figures'
    out.mkdir(parents=True, exist_ok=True)
    def save(name):
        plt.tight_layout(); plt.savefig(out/name, dpi=150); plt.close()
    train[TARGET].value_counts().reindex([0,1]).plot.bar(rot=0, title='Training class counts')
    plt.xlabel('Subscription (0=no, 1=yes)'); plt.ylabel('Count'); save('class_distribution.png')
    train['age'].plot.hist(bins=25, title='Training age distribution'); plt.xlabel('Age'); save('age_distribution.png')
    train['balance'].plot.hist(bins=60, title='Training balance distribution'); plt.xlabel('Balance (EUR)'); save('balance_distribution.png')
    groups = train.assign(age_group=pd.cut(train.age,[17,24,34,44,54,64,120]))
    groups.groupby('age_group', observed=True)[TARGET].mean().plot.bar(title='Subscription rate by age', rot=30); plt.ylabel('Rate'); save('subscription_by_age.png')
    for c in ['job','education','poutcome']:
        train.groupby(c)[TARGET].mean().sort_values().plot.barh(title=f'Training subscription rate by {c}'); plt.xlabel('Rate'); save(f'subscription_by_{c}.png')
