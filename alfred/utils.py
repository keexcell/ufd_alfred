# standard
import numpy as np
import pandas as pd
import yaml
import os
# astro specific
import astropy
from astropy.table import Table
from astropy.coordinates import SkyCoord
from astropy import units as u
# project specific
from alfred import DataObjects

with open('config.yaml', 'r') as ymlfile:
    cfg = yaml.load(ymlfile, Loader=yaml.SafeLoader)
    pckg_dir = os.path.expandvars(cfg['setup']['pckg_dir'])

def normalize_array(y_array, x_array):
    y_array = np.array(y_array)
    area = np.trapezoid(y_array, x=x_array)
    norm_arr = y_array/area
    return norm_arr

# function to check if the data doesn't exist already and if I want to rewrite it
def check_if_query(path, preload):
    '''
    preload = True means that I want to use the preloaded / saved data instead of querying again
    returns True if you should query again
    returns False if you should not requery again
    '''
    if preload==False:
        # you don't want to use saved data, so automatically true to requery
        return True
    else:
        # use saved data if it exists
        if not os.path.exists(path):
            #merged data file doesn't exist yet, so have to query
            return True
        else:
            # want to preload and data exists, so don't query
            return False
    

def columns_to_query(COLS, bands, output_type='list'):
    INCOLS = []
    for band in bands:
        INCOLS += [col.replace('{band}', band) if '{band}' in col else col for col in COLS]
    INCOLS = list(dict.fromkeys(INCOLS))
    if output_type == 'string' or output_type == 'str':
        INCOLS = ", ".join(INCOLS)
    return INCOLS

def flux2mag(flux):
    zeropoint = 31.4
    flux = np.ma.filled(np.ma.asarray(flux, dtype=float), fill_value=np.nan)
    #flux = np.asarray(flux, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        mag = -2.5 * np.log10(flux) + zeropoint
    mag[~np.isfinite(mag)] = np.nan
    #if index is not None:
    #    return pd.Series(mag, index=index)
    return mag

def flux2correctedmag(flux, ra, dec, band):
    from dustmaps.sfd import SFDQuery
    from dustmaps.config import config
    config.reset()
    config['data_dir'] = pckg_dir+'/dustmaps'

    sfd = SFDQuery()
    R_dict = {'I':1.83,'Y':0.98,'J':0.60,'H':0.31}

    if ra.unit != u.deg:
        ra = ra*u.deg
    if dec.unit != u.deg:
        dec = dec*u.deg
    coord = SkyCoord(ra, dec, frame='icrs')
    mag = flux2mag(flux)
    ebv = sfd(coord)
    R = R_dict[band]
    mag_0 = mag - R*ebv
    return mag_0

# def flux2mag(flux):
#    return (flux*u.nJy).to(u.ABmag).value <-- this instead ??

def fluxerr2magerr(flux, flux_err):
    flux = np.ma.filled(np.ma.asarray(flux, dtype=float), fill_value=np.nan)
    #index = flux.index if hasattr(flux, 'index') else None
    #flux = np.asarray(flux, dtype=float)
    #flux_err = np.asarray(flux_err, dtype=float)
    flux_err = np.ma.filled(np.ma.asarray(flux_err, dtype=float), fill_value=np.nan)
    with np.errstate(invalid='ignore', divide='ignore'):
        magerr = (2.5 / np.log(10)) * (flux_err / flux)
    magerr[~np.isfinite(magerr)] = np.nan
    #if index is not None:
    #    return pd.Series(mag, index=index)
    return magerr

def handle_ma_arr(astropyTable, solution='fill'):
    new_astropyTable = astropyTable
    if solution=='fill':
        for col in astropyTable.colnames:
            if isinstance(astropyTable[col], astropy.table.MaskedColumn):
                astropyTable[col] = np.ma.filled(np.ma.asarray(astropyTable[col], dtype=float), fill_value=np.nan)
    elif solution=='compress':
        astropyTable = np.ma.compressed(astropyTable)
    return astropyTable

def write_peak_result(Peaks_struct, file_path, save_format='ascii.ecsv'):
    if len(Peaks_struct)==0:
        nan_array = [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]
        noPeak = [DataObjects.Peak(nan_array, np.nan, np.nan, np.nan, np.nan, np.nan)]
        PeakTable = peak_list2table(noPeak)
    elif type(Peaks_struct)==list:
        PeakTable = peak_list2table(Peaks_struct)
    else:
        PeakTable = Peaks_struct
    PeakTable.write(file_path, format = save_format, overwrite = True)
    
def peak_list2table(PeaksList):
    arr = np.array([Peak.make_tuple() for Peak in PeaksList])
    PeakTable = Table(arr, names=PeaksList[0].list_labels(return_type='tuple units dtype'))
    return PeakTable

def get_tract(field):
    with open('config.yaml', 'r') as ymlfile:
        cfg = yaml.load(ymlfile, Loader=yaml.SafeLoader)
        survey = cfg['opt_survey']
        tract_dict = cfg[survey]['field2tract_dict']
    '''
    Input: field -- str, name of field in LSST data (case sensitive)
    Output: tracts -- list of ints, all the tracts that lie in the definition of that field
                            (depends on data release,
                            this function will always (try to) be the most up-to-date data release)
    '''
    #for DP1, from https://portal.nersc.gov/cfs/lsst/dp1/contributed-notebooks/DP1_Detector_Visits_NB1.html
    try:
        return tract_dict[field]
    except:
        raise Exception('Field not found. Check capitalization or spelling')

def get_field(tract):
    with open('config.yaml', 'r') as ymlfile:
        cfg = yaml.load(ymlfile, Loader=yaml.SafeLoader)
        survey = cfg['opt_survey']
        tract_dict = cfg[survey]['field2tract_dict']
    '''
    Input: tract -- int, single tract number
    Output: field -- str, field in which that tract is defined
    '''
    field_dict = {}
    for f in tract_dict.keys():
        for t in tract_dict[f]:
            field_dict[t] = f
    try:
        return field_dict[tract]
    except:
        raise Exception('Tract not found, check scope of data release')