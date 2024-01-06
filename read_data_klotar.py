# -*- coding: utf-8 -*
import numpy as np
import pandas as pd
import seaborn as sns
import pylab as pl    
from sklearn.model_selection import train_test_split

pl.rc('text', usetex=True)
pl.rc('font',**{'family':'serif','serif':['Palatino']})

from sklearn.preprocessing import LabelEncoder

from shapely.geometry import Point
import geopandas as gpd
from geopandas import GeoDataFrame


#%%
def read_klotar(dataset='K$_{10}$', test=1, seed=None, plot=True):
    #%% 
    #fn='./data/data_glorise/df_nut.csv'
    #X = pd.read_csv(fn)
    fn='./data/data_klotar/data.xlsx'
    df = pd.read_excel(fn)
    df.dropna(inplace=True)
    #l=len(df); a=[i for i in range(l)]; k=np.random.choice(a, size=int(0.3*l), replace=False)
    k=[  2,   7,   9,  13,  14,  21,  24,  25,  30,  32,  33,  38,  41,
             45,  50,  55,  56,  57,  59,  64,  67,  68,  74,  76,  78,  81,
             82,  83,  85,  88,  89,  95, 100, 109, 110, 116, 119, 127, 130,
            132, 135, 136, 137, 144, 145, 146, 155, 156, 157, 158, 162, 172,
            174, 177, 178, 179, 180, 185, 187, 189, 190, 193, 194, 196, 201,
            202, 206, 208, 210, 211, 213, 215, 219, 221, 224, 233, 247, 248,
            250, 252, 253, 256, 257, 263, 264, 268, 277, 281, 285, 291, 297,
            298, 301, 303, 305, 306, 307, 309, 310, 313, 319, 321, 325, 326,
            329, 331, 333, 335, 342, 347, 349, 350, 352, 354, 360, 362, 372,
            375, 377, 378, 379, 385, 393, 394, 395, 396, 404, 405, 415, 426,
            427, 439, 440, 447, 449]
    if test==0:
        k=[]
     
    df.columns = [c.replace('Ku','K$_{10}$') for c in df.columns]
    df.columns = [c.replace('Ks','K$_{S}$') for c in df.columns]

    
    target_names=['K$_{10}$', 'K$_{S}$']
    variable_names=list(df.columns.drop(target_names))
    target_names=[dataset]
    #variable_names = ['LL', 'PI', 'S', 'FA', 'M', 'A/B', 'Na/Al', 'Si/Al', ]
    X=df[variable_names]
    y=df[target_names]
       
    categorical_columns=[]   
    for cc in categorical_columns:
        #print(cc)       
        le = LabelEncoder(); 
        le.fit(X[cc].values.ravel()); 
        X[cc] = le.transform(X[cc].values.ravel()).reshape(-1,1)
        #classes = dict(zip(le.transform(le.classes_), le.classes_))

    if test==-1:
        X_train, X_test, y_train, y_test = train_test_split(X[variable_names], y[target_names], test_size=0.3, random_state=seed)
    else:        
        k
        X_train, y_train = X.drop(k, axis=0)[variable_names], y.drop(k, axis=0)[target_names]
        X_test , y_test  = X.iloc[k][variable_names], y.iloc[k][target_names]
    

    #X_train, y_train = X[variable_names], X[train][target_names]
    #X_test , y_test  = pd.DataFrame([[],]), pd.DataFrame([[],])
    
    df = pd.concat([X,y], axis=1)

    if plot:
        pl.figure(figsize=(5, 4))
        corr = df.corr()
        mask = np.triu(np.ones_like(corr, dtype=np.bool))
        heatmap = sns.heatmap(corr, mask=mask, vmin=-1, vmax=1, annot=True, cmap='BrBG',)
        #heatmap = sns.heatmap(corr, mask=None, vmin=-1, vmax=1, annot=True, cmap='BrBG',)
        heatmap.set_title(dataset+': Correlation Heatmap ', fontdict={'fontsize':12}, pad=12);
        pl.savefig(dataset+'_heatmap_correlation'+'.png',  bbox_inches='tight', dpi=300)
        pl.show()
    
    n=len(y_train);     
    n_samples, n_features = X_train.shape 

    df_train=X_train.copy(); df_train[target_names]=y_train
    stat_train = df_train.describe().T
    #print(stat_train.to_latex(),)
    stat_train.to_latex(buf=(dataset+'_train'+'.tex').lower(), index=False, caption='Basic statistics for dataset '+dataset+'.')

    
    task = 'regression' #if target_names[0]=='UCS' else 'classification'
    regression_data =  {
      'task'            : task,
      'name'            : dataset,
      'feature_names'   : np.array(variable_names),
      'target_names'    : target_names,
      'n_samples'       : n_samples, 
      'n_features'      : n_features,
      'X_train'         : X_train.values,
      'y_train'         : y_train.values.T,
      'X_test'          : X_test.values,
      'y_test'          : y_test.values.T,
      'targets'         : target_names,
       #'true_labels'     : classes,
      'predicted_labels': None,
      'descriptions'    : 'None',
      'reference'       : "https://datadryad.org/stash/dataset/doi:10.5061/dryad.ph0b6k8;  https://doi.org/10.2136/vzj2018.07.0141",
      'items'           : None,
      'normalize'       : None,
      }
    #%%
    return regression_data
        
#%%


if __name__ == "__main__":     
    D = read_klotar()
    print(D['name'], D['n_samples'])
    print(D['feature_names'])
    