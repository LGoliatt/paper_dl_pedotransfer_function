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
def read_pedotransfer(dataset='Brazil', seed=None, plot=True):
    #%% 
    if dataset=='Amazon':
        fn='./data/data_pedotransfer/data.xlsx'
        variable_names=['Clay', 'Sand', 'BD', 'PR', 'GMD', 'MWD', 'OM', 'CEC', 'T0',]
    else:
        fn='./data/data_pedotransfer/datacovariate.xlsx'
        variable_names=['OM', 'S', 'Si', 'Cl', 'BD', ]
    
    df = pd.read_excel(fn, sheet_name=dataset)
    df.dropna(inplace=True)
    target_names=df.columns.drop(variable_names)
    
    X=df[variable_names]
    y=df[target_names]
       
    categorical_columns=[]   
    for cc in categorical_columns:
        #print(cc)       
        le = LabelEncoder(); 
        le.fit(X[cc].values.ravel()); 
        X[cc] = le.transform(X[cc].values.ravel()).reshape(-1,1)
        #classes = dict(zip(le.transform(le.classes_), le.classes_))

    X_train, X_test, y_train, y_test = train_test_split(X[variable_names], y[target_names], test_size=0.3, random_state=seed)
    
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

    #df_train=X_train.copy(); df_train[target_names]=y_train
    #stat_train = df_train.describe().T
    #print(stat_train.to_latex(),)
    #stat_train.to_latex(buf=(dataset+'_train'+'.tex').lower(), index=False, caption='Basic statistics for dataset '+dataset+'.')

    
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
      'reference'       : "https://doi.org/10.2136/vzj2019.06.0063; https://data.mendeley.com/datasets/c6zgvgtkyc/1",
      'items'           : None,
      'normalize'       : None,
      }
    #%%
    return regression_data
        
#%%


if __name__ == "__main__":     
    datasets=[
        read_pedotransfer(dataset='Brazil'),
        read_pedotransfer(dataset='Denmark'),
        ]
    for D in datasets:
        print(D['name'], D['n_samples'])
        print(D['feature_names'])
        