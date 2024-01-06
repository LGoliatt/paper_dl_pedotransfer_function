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
def read_mehdi(dataset='K$_{10}$', test=1, seed=None, plot=True):
    #%% 
    #fn='./data/data_glorise/df_nut.csv'
    #X = pd.read_csv(fn)
    fn='./data/data_mehdi/mehdi.xlsx'
    df = pd.read_excel(fn, sheet_name='Metadata',header=1)
    cols=[#'Code', 
          'Clay', 'Silt', 'Sand', 
          #'Texture Class', 'TextureCode', 'Gravel', 
          'dg', 'Sg', 'OC', 'Db', 
          #'Dp', 
          'Ksat', 'WC_s', 
          #'WC_i', 'FC',
           #'PWP', 'WC_r', 'WAS', 'MWD', 'GMD', 'EC', 'pH', 'Gypsum', 'CCE', 'CEC',
           #'SAR', 'DiscRedius', 'Instrument', 'Vegetation cover',
           #'Landuse (reported by data owners)', 'Landuse (classifed)',
           #'Landuse_Code', 'Rainfal intensity', 'Slope', 'Treatment', 'Crust',
           #'Sand contact layer', 'Unnamed: 38',
           ]
    df=df[cols]
    df.dropna(inplace=True)
    df.index=range(len(df))
    
    df['Ksat']=np.log10(df['Ksat'].values)
    #df['Ksat']=np.log(df['Ksat'].values)
    
    #df.columns = [c.replace('Ku','K$_{10}$') for c in df.columns]
    #df.columns = [c.replace('Ks','K$_{S}$') for c in df.columns]
    
    target_names=['Ksat']
    variable_names=list(df.columns.drop(target_names))
    #target_names=[dataset]
    X=df[variable_names]
    y=df[target_names]
       
    categorical_columns=[]   
    for cc in categorical_columns:
        #print(cc)       
        le = LabelEncoder(); 
        le.fit(X[cc].values.ravel()); 
        X[cc] = le.transform(X[cc].values.ravel()).reshape(-1,1)
        #classes = dict(zip(le.transform(le.classes_), le.classes_))

    numerical_columns=[]
    numerical_columns = df.columns.drop(categorical_columns)
    for cc in numerical_columns:
        df[cc]=df[cc].values*1.0
     
    k=None
    if test==-1:
        X_train, X_test, y_train, y_test = train_test_split(X[variable_names], y[target_names], test_size=0.3, random_state=seed)
    else:                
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
      'reference'       : "https://doi.org/10.3390/w14111729",
      'items'           : None,
      'normalize'       : None,
      }
    #%%
    return regression_data
        
#%%


if __name__ == "__main__":     
    D = read_mehdi(test=-1)
    print(D['name'], D['n_samples'])
    print(D['feature_names'])
    