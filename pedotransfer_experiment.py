#!/usr/bin/python
# -*- coding: utf-8 -*-    
import numpy as np
import pandas as pd
import os
import sys, getopt
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr

from sklearn.model_selection import GridSearchCV, RandomizedSearchCV


import sys
if not sys.warnoptions:
    import warnings
    warnings.simplefilter("ignore")
    

import functools
import warnings
from scipy import stats
import matplotlib.pyplot as plt
import numpy as np
import os
from sklearn.ensemble import ExtraTreesRegressor,RandomForestRegressor, GradientBoostingRegressor

from xgboost import XGBRegressor 
#%%

program_name = sys.argv[0]
arguments = sys.argv[1:]
count = len(arguments)

#print ("This is the name of the script: ", program_name)
#print ("Number of arguments: ", len(arguments))
#print ("The arguments are: " , arguments)

if len(arguments)>0:
    if arguments[0]=='-r':
        run0 = int(arguments[1])
        n_runs = run0+1
else:
    run0, n_runs = 0, 1


#%%
def RMSE(y, y_pred):
    y, y_pred = np.array(y).ravel(), np.array(y_pred).ravel()
    error = y -  y_pred    
    return np.sqrt(np.mean(np.power(error, 2)))
#------------------------------------------------------------------------------   
def MAPE(y_true, y_pred):    
  y_true, y_pred = np.array(y_true).ravel(), np.array(y_pred).ravel()
  return np.mean(np.abs(y_pred - y_true)/np.abs(y_true))*100
  #return RMSE(y, y_pred)
#------------------------------------------------------------------------------   

best_r2=1e12
from scipy.stats import randint as sp_randInt
from scipy.stats import uniform as sp_randFloat

param_dist = {"max_depth": [3, None],
              "max_features": sp_randInt(1, 11),
              "min_samples_split": sp_randInt(1, 11),
              "min_samples_leaf": sp_randInt(1, 11),
              "bootstrap": [True, False],
              "criterion": ["gini", "entropy"]}

parameters = {"learning_rate": sp_randFloat(),
                  "subsample"    : sp_randFloat(),
                  "n_estimators" : sp_randInt(10, 1000),
                  "max_depth"    : sp_randInt(2, 10)
                 }

#%%
from read_data_pedotransfer import *
from read_data_z3 import *
from read_data_klotar import *
from read_data_mehdi import *

run0, n_runs=0,1
pd.options.display.float_format = '{:.3f}'.format
for run in range(run0, n_runs):
        random_seed=int(run+123)
        datasets = [
        read_pedotransfer(dataset='Amazon', seed=random_seed, plot=False),
        read_pedotransfer(dataset='Brazil' , seed=random_seed, plot=False),
        read_pedotransfer(dataset='Denmark', seed=random_seed, plot=False), # https://acsess.onlinelibrary.wiley.com/doi/10.2136/vzj2019.06.0063
        read_klotar(dataset='K$_{10}$', test=-1, seed=random_seed, plot=False),
        read_klotar(dataset= 'K$_{S}$', test=-1, seed=random_seed, plot=False),
        read_mehdi(dataset='K$sat$', test=-1, seed=random_seed, plot=False),            
        ]

        for dataset in datasets:#[:1]:
            dr=dataset['name'].replace(' ','_').replace("'","").lower()
            path='./pkl_'+dr+'/'
            os.system('mkdir -p '+path)
            
            #for (target,y_train,y_test) in zip(dataset['target_names'], dataset['y_train'], dataset['y_test']):                        
            for tk, tn in enumerate(dataset['target_names']):
                print (tk, tn)
                target                          = dataset['target_names'][tk]
                y_train_, y_test_               = dataset['y_train'][tk], dataset['y_test'][tk]
                dataset_name, X_train, X_test   = dataset['name'], dataset['X_train'], dataset['X_test']
                n_samples_train, n_features     = dataset['n_samples'], dataset['n_features']
                task, normalize                 = dataset['task'], dataset['normalize']
                y_train                         = y_train_
                y_test                          = y_test_
                n_samples_test                  = len(y_test)
                np.random.seed(random_seed)
    
                s=''+'\n'
                s+='='*80+'\n'
                s+='Dataset                    : '+dataset_name+' -- '+target+'\n'
                s+='Number of training samples : '+str(n_samples_train) +'\n'
                s+='Number of testing  samples : '+str(n_samples_test) +'\n'
                s+='Number of features         : '+str(n_features)+'\n'
                s+='Normalization              : '+str(normalize)+'\n'
                s+='Task                       : '+str(dataset['task'])+'\n'
                s+='Reference                  : '+str(dataset['reference'])+'\n'
                s+='='*80
                s+='\n'            
                
                #print(s)
                feature_names=dataset['feature_names']
                #feature_names = [i.replace('_{-0}', '') for i in feature_names]
                #np.random.seed(random_seed)
                
                X_all,y_all = np.r_[X_train, X_test],np.r_[y_train, y_test]
                n_samples_all = X_all.shape[0]                
                
                #model=model = GradientBoostingRegressor(random_state=random_seed)
                #clf = RandomizedSearchCV(estimator=model, 
                #                         param_distributions = parameters,
                #                         random_state=random_seed,
                #                         verbose=0,
                #                         cv = 5, n_iter = 100, n_jobs=-1)
                #@clf=GradientBoostingRegressor(n_estimators=300,  max_depth=3, random_state=random_seed)
                clf=XGBRegressor(n_estimators=50, max_depth=3, random_state=random_seed)
                #clf.fit(X_all,y_all)
                clf.fit(X_train,y_train)
                y_train_pred = clf.predict(X_train)
                y_test_pred  = clf.predict(X_test)
                
                #%% 
                clf_name=clf.__str__().split('(')[0]
                pl.figure()#(random_seed+0)
                pl.plot(y_train.ravel(),     y_train.ravel(), 'k-', label=None, alpha=0.8,)
                pl.plot(y_train.ravel(), 1.2*y_train.ravel(), 'y-', label=None, alpha=0.8,)
                pl.plot(y_train.ravel(), 0.8*y_train.ravel(), 'c-', label=None, alpha=0.8,)

                pl.plot(y_test.ravel(),    y_test.ravel(), 'k-', label=None, alpha=0.8,)
                pl.plot(y_test.ravel(), 1.2*y_test.ravel(), 'y-', label='20\% inc.', alpha=0.8,)
                pl.plot(y_test.ravel(), 0.8*y_test.ravel(), 'c-', label='20\% dec.', alpha=0.8,)

                pl.plot(y_train.ravel(), y_train.ravel(), 'k-', label=None, alpha=0.8,)
                pl.plot(y_train.ravel(), y_train_pred.ravel(), 'b.',label='Train', alpha=0.79,)
                if n_samples_test > 0:
                    pl.plot(y_test.ravel(), y_test.ravel(), 'k-', label=None, alpha=0.8,)
                    pl.plot(y_test.ravel(), y_test_pred.ravel(), 'r.' ,label='Test', alpha=0.79,)
                pl.ylabel(dataset_name)
                pl.gca().set_aspect('equal')                
                pl.legend()
                r2=r2_score(y_test.ravel(), y_test_pred.ravel())
                r=stats.pearsonr(y_test.ravel(), y_test_pred.ravel())[0]
                rmse=RMSE(y_test.ravel(), y_test_pred.ravel())                
                mape=MAPE(y_test.ravel(), y_test_pred.ravel())   
                pl.ylabel(dataset_name)
                pl.title(dataset_name+': '+tn+
                         ' (Testing) - '+clf_name+
                         '\n R$^2$='+str('%1.3f' % r2)
                         +'\t RMSE='+str('%1.3f' % rmse)
                         #+'\t MAPE='+str('%1.3f' % mape)
                         +'\t R='+str('%1.3f' % r)                                
                         )
            
                pl.show()
                #%%

              