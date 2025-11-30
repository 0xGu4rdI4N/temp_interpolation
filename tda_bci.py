#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Topological data analysis applied on brain-computer interfaces

Steps: read data
       time delay embedding
       filtration
       feature extraction
       classification
       
       
This is a minimal working example. You can define your own classifier 
(e.g.LogisticRegression(), RandomForestClassifier() etc.)
and topological features (e.g. NumberOfPoints(), Amplitude(), 'persistence' etc.)

"""
import numpy as np
from matplotlib import pyplot as plt

# mne import
from mne import Epochs, pick_types, events_from_annotations
from mne.io import read_raw_gdf
from mne.decoding import CSP

from pyriemann.classification import TSclassifier
from pyriemann.estimation import Covariances

# giotto-tda import
from gtda.time_series import TakensEmbedding, SingleTakensEmbedding
from gtda.homology import VietorisRipsPersistence
from gtda.diagrams import Amplitude, PersistenceEntropy, NumberOfPoints, Filtering

# sklearn import
from sklearn.model_selection import cross_val_score, KFold
from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression

def time_delay_embedding(data, tau, eb_dim, stride):
    """Embed data into phase space via time delay embedding.
    
    Parameters
    ----------
    data : ndarray, shape (n_epochs, n_channels, n_samples)
           EEG epochs data.
    tau : int, time delay
    eb_dim : int, embedding dimension
    stride : int, stride duration between two consecutive embedded points
        
    Returns
    -------
    x_embedded : ndarray, shape (n_epochs, n_channels, eb_dim, n_samples)
        embedded data.
    """
    embedder = TakensEmbedding(time_delay=tau, 
                               dimension=eb_dim, 
                               stride=stride, 
                               flatten=False)
    x_embedded = embedder.fit_transform(data)
    return x_embedded

def filtration_feature_extraction(x_embedded, homo_dim, homology_dimensions, feature):
    """Filtration and feature extraction.
    
    Parameters
    ----------
    x_embedded : ndarray, shape (n_epochs, n_channels, n_samples)
           time delay embedded EEG data.
    homology_dimensions : list, dimensions of the topological features to be detected
    homo_dim : int, length of homology_dimensions
    feature : topological feature, either a predefined feature in giotto-tda 
              or a string for 'persistence'
              (https://giotto-ai.github.io/gtda-docs/0.5.1/modules/diagrams.html#features)
        
    Returns
    -------
    feature_extracted : ndarray, shape (n_epochs, homodim*n_channels)
         extracted topological features.
    """
    VR = VietorisRipsPersistence(
        homology_dimensions=homology_dimensions, 
        n_jobs=-1)
    flt = Filtering()  # filter to remove near diagonal points
    
    n_epoch, n_chan, _, _ = x_embedded.shape
    feature_extracted = np.zeros((n_epoch, n_chan, homo_dim))
    for ep in np.arange(n_epoch):
        diagrams = VR.fit_transform(x_embedded[ep, :, :, :])
        # filter the diagrams    
        diagrams_filtered = flt.fit_transform(diagrams)
        # extract topological features
        if feature == 'persistence':
            # mean persistence
            for d in np.arange(homo_dim):
                for chan in np.arange(n_chan):
                    idx = (diagrams_filtered[chan, :, 2] == d)
                    feature_extracted[ep, chan, d] = np.mean(
                        diagrams_filtered[chan, idx, 1]-diagrams_filtered[chan, idx, 0])
        else:
            feature_extracted[ep, :,  :] = feature.fit_transform(diagrams_filtered)
            
    return feature_extracted.reshape(n_epoch, -1)

def normalize(x):
    """normalize epochs data

    Parameters
    ----------
    x : ndarray, shape (n_epochs, n_channels, n_samples)
        EEG epochs data.

    Returns
    -------
    x : ndarray, shape (n_epochs, n_channels, n_samples)
        normalized EEG epochs data.

    """
    [nt, nc, _] = x.shape
    for t in np.arange(nt):
        for c in np.arange(nc):
            sig = x[t, c, :]
            x[t, c, :] = (sig - np.mean(sig))/np.std(sig)
    return x

def main():
    ### set parameters ###
    data_dir = '/home/xuxiaoqi/Documents/Data/BCICIV_2a/Train/'
    sub = 0
    # homology parameters
    homo_dim = 3
    homology_dimensions = [0, 1, 2]
    # time delay parameters
    tau = 8
    eb_dim = 4
    stride = 5
    # cross validation
    n_fold = 10
    cv = KFold(n_fold, shuffle=False)
    # feature and classifier
    feature = PersistenceEntropy()
    clf = SVC(kernel="linear")
    
    # read data
    datapath = data_dir + 'A0' + str(sub+1) + 'T.gdf'
    raw = read_raw_gdf(datapath, preload=True)
    
    # Band-pass filter
    raw.filter(8, 30, fir_design='firwin')
    
    # find events
    events, _ = events_from_annotations(raw)
    event_id = {'Left': 7,
                'Right': 8}
    
    # Epoching and load data
    picks = pick_types(raw.info, meg=False, eeg=True, stim=False, eog=False)
    epochs = Epochs(raw, events, event_id, baseline=None, tmin=0.5, tmax=2.5)
    labels = epochs.events[:, -1]
    data = epochs.get_data()[:, :22, :]  # use only 22 EEG channels
    
    # time delay embedding
    x_embedded = time_delay_embedding(data, tau, eb_dim, stride)
    
    # filtration and feature extraction
    topo_feature = filtration_feature_extraction(x_embedded, 
                                                 homo_dim, 
                                                 homology_dimensions, 
                                                 feature)
    
    # classification
    scores = cross_val_score(clf,
                             topo_feature,
                             labels,
                             cv=cv,
                             n_jobs=-1)
    print(np.mean(scores))
    
    return 