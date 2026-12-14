#standard
import os
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
#astro specific
from astropy.table import Table
from astropy import units as u
#project specific
from alfred import utils, masks_and_filters, plotting_functions, search_tools
from ugali.utils import projector

class Data():
    def __init__(self, data, *args, **kwargs):
        self.data = data

    def apply_mask(self, mask):
        ## takes in a mask, applies it to the df, then returns another Data object
        new_data = self.data[mask]
        return Data(new_data)

class Band():
    def __init__(self, mag_tuple, name):
        mag0, mag, magerr = mag_tuple
        self.mag = mag0
        self.mag_dusty = mag
        self.magerr = magerr
        self.str = name
        
    def apply_mask(self, mask):
        ## takes in a mask, applies it to the df, then returns another Data object
        new_mag = self.mag[mask]
        new_dustymag = self.mag_dusty[mask]
        new_err = self.magerr[mask]
        return Band((new_mag, new_dustymag, new_err), self.str)

class LSSTData(Data):
    def __init__(self, data, survey='',**kwargs):
        super().__init__(data, **kwargs)
        self.release = survey
        self.survey = survey
        #self.tract = tract
        #self.field = utils.get_field(tract)

        ## coordinates
        self.ra_limits = (data['coord_ra'].min(), data['coord_ra'].max())
        self.dec_limits = (data['coord_dec'].min(), data['coord_dec'].max())
        self.ra = data['coord_ra']
        self.dec = data['coord_dec']
        self.basis1 = data['coord_ra']
        self.basis2 = data['coord_dec']

        ## Rubin bands
        self.g = Band(data['g_psfFlux'], data['g_psfFluxErr'], 'g')
        self.r = Band(data['r_psfFlux'], data['r_psfFluxErr'], 'r')
        self.i = Band(data['i_psfFlux'], data['i_psfFluxErr'], 'i')
        self.z = Band(data['z_psfFlux'], data['z_psfFluxErr'], 'z')
        #then because I have so many functions already defined, some retroactive definitions:
        self.g_mag = self.g.mag
        self.g_magerr = self.g.magerr
        self.r_mag = self.r.mag
        self.r_magerr = self.r.magerr
        self.i_mag = self.i.mag
        self.i_magerr = self.i.magerr
        self.z_mag = self.z.mag
        self.z_magerr = self.z.magerr

    ## morphology
    def band_psfmincmodel(self, band):
        psf_flux = utils.flux2mag(self.data[f'{band}_psfFlux'])
        cmodel_flux = utils.flux2mag(self.data[f'{band}_cModelFlux'])
        return psf_flux - cmodel_flux
    def band_psfdivcmodel(self, band):
        psf_flux = utils.flux2mag(self.data[f'{band}_psfFlux'])
        cmodel_flux = utils.flux2mag(self.data[f'{band}_cModelFlux'])
        return psf_flux / cmodel_flux

    def apply_mask(self, mask):
        ## takes in a mask, applies it to the df, then returns another Data object
        new_data = self.data[mask]
        return LSSTData(new_data, self.survey)

    def clean(self, bands):
        return masks_and_filters.clean_lsst(self.data, bands)        

class EuclidData(Data):
    def __init__(self, data, isoband1, isoband2, mode, survey='', **kwargs):
        super().__init__(data, **kwargs)
        self.release = survey
        self.survey = survey #I realized release might be more confusing than survey? 
                                    #will try to fix where I use .release attribute

        ## coordinates
        self.ra = data['RIGHT_ASCENSION']
        self.dec = data['DECLINATION']
        self.basis1 = data['RIGHT_ASCENSION']
        self.basis2 = data['DECLINATION']

        ## Euclid bands (flux given in mu_Jy)
        num = 2 #as suggested in Zerjal et al
        #convert fluxes to nJy, that's what the flux -> mag functions assume
        self.mode = mode
        band_dict = {}
        if mode == 1:
            form = ['FLUX_{band}_TEMPLFIT','FLUXERR_{band}_TEMPLFIT']
            bands = [f'VIS_TO_{isoband2}','H','J','Y']
        elif mode==2:
            form = ['FLUX_{band}_2FWHM_APER','FLUXERR_{band}_2FWHM_APER']
            bands = ['VIS','H','J','Y']
        for band in bands:
            fluxcol = form[0].replace("{band}",band)
            fluxerrcol = form[1].replace("{band}",band)
            mag = utils.flux2mag(data[fluxcol]*(10**3))
            magerr = utils.fluxerr2magerr(data[fluxcol]*(10**3), data[fluxerrcol]*(10**3))
            if 'VIS_TO' in band:
                name = 'I'
            else:
                name = band
            mag0 = utils.flux2correctedmag(data[fluxcol]*(10**3), self.ra, self.dec, name)
            band_dict[name] = (mag0, mag, magerr)
        self.VIS = Band(band_dict['I'], 'I')
        self.H = Band(band_dict['H'], 'H')
        self.Y = Band(band_dict['Y'], 'Y')
        self.J = Band(band_dict['J'], 'J')
        #then because I have so many functions already defined, some retroactive definitions:
        self.VIS_mag = self.VIS.mag
        self.VIS_magerr = self.VIS.magerr
        self.H_mag = self.H.mag
        self.H_magerr = self.H.magerr
        self.Y_mag = self.Y.mag
        self.Y_magerr = self.Y.magerr
        self.J_mag = self.J.mag
        self.J_magerr = self.J.magerr

        band_dict = {'I' : self.VIS, 'H' : self.H, 'Y' : self.Y, 'J' : self.J}
        self.band1 = band_dict[isoband1]
        self.band2 = band_dict[isoband2]

        ## morphology
        self.pointlikeprob = data['POINT_LIKE_PROB']
        self.ellipticity = data['ELLIPTICITY']
        self.mumax_minus_mag = self.data['MUMAX_MINUS_MAG']

    def apply_mask(self, mask):
        ## takes in a mask, applies it to the df, then returns another Data object
        new_data = self.data[mask]
        return EuclidData(new_data, self.band1.str, self.band2.str, self.mode, survey=self.survey)

    def clean(self, flags, bands = None, fwhm_limit = 1.5):
        return masks_and_filters.clean_euclid(self.data, flags, bands = None, fwhm_limit = 1.5)
        

class DESData(Data):
    def __init__(self, data, survey='',**kwargs):
        super(DESData, self).__init__(data,**kwargs)
        self.release = survey
        self.survey = survey
        
        ## coordinates
        self.ra_limits = (data['alphawin_j2000'].min(), data['alphawin_j2000'].max())
        self.dec_limits = (data['deltawin_j2000'].min(), data['deltawin_j2000'].max())
        self.ra = data['alphawin_j2000']
        self.dec = data['deltawin_j2000']
        self.basis1 = data['alphawin_j2000']
        self.basis2 = data['deltawin_j2000']

        ## DES bands
        self.g = Band(data['psf_mag_aper_8_g_corrected'], data['psf_mag_err_aper_8_g'], 'g', input_type='mag')
        self.r = Band(data['psf_mag_aper_8_r_corrected'], data['psf_mag_err_aper_8_r'], 'r', input_type='mag')
        self.i = Band(data['psf_mag_aper_8_i_corrected'], data['psf_mag_err_aper_8_i'], 'i', input_type='mag')
        self.z = Band(data['psf_mag_aper_8_z_corrected'], data['psf_mag_err_aper_8_z'], 'z', input_type='mag')
        self.y = Band(data['psf_mag_aper_8_y_corrected'], data['psf_mag_err_aper_8_y'], 'y', input_type='mag')
        #then because I have so many functions already defined, some retroactive definitions:
        self.g_mag = self.g.mag
        self.g_magerr = self.g.magerr
        self.r_mag = self.r.mag
        self.r_magerr = self.r.magerr
        self.i_mag = self.i.mag
        self.i_magerr = self.i.magerr
        self.z_mag = self.z.mag
        self.z_magerr = self.z.magerr
        
    def apply_mask(self, mask):
        ## takes in a mask, applies it to the df, then returns another Data object
        new_data = self.data[mask]
        return DESData(new_data, self.survey)

    def clean(self):
        return masks_and_filters.clean_des(self.data)
    
        

class LSSTnEuclidData(LSSTData, EuclidData):
    def __init__(self, merged_data, survey='', coord_choice='LSST', **kwargs):
        LSSTData.__init__(self, data=merged_data, survey=survey, **kwargs)
        EuclidData.__init__(self, data=merged_data, survey=survey, **kwargs)

        if coord_choice=='LSST':
            self.ra = merged_data['coord_ra']
            self.dec = merged_data['coord_dec']
        else:
            self.ra = merged_data['RIGHT_ASCENSION']
            self.dec = merged_data['DECLINATION']
        self.coord_choice = coord_choice
        self.release = survey
        self.survey = survey

    def apply_mask(self, mask):
        ## takes in a mask, applies it to the df, then returns another Data object
        new_data = self.data[mask]
        return LSSTnEuclidData(new_data, self.survey, coord_choice=self.coord_choice)

    def clean(self, lsst_bands, euclid_flags, euclid_bands=None, fwhm_limit=1.5, **kwargs):
        '''
        kwargs = lsst_bands, euclid_flags, euclid_bands, fwhm_limit
        '''
        mask = masks_and_filters.clean_lsst(self.data,bands=lsst_bands)
        mask &= masks_and_filters.clean_euclid(self.data,flags=euclid_flags,bands=euclid_bands,fwhm_limit=fwhm_limit)
        return mask

    def iso_band_initialize(self, iso_band1, iso_band2):
        band_dict = {'g' : self.g, 'r' : self.r, 'i' : self.i, 'z' : self.z, 'y' : self.y,
                    'I' : self.VIS, 'Y' : self.Y, 'J' : self.J, 'H' : self.H}
        self.band1 = band_dict[iso_band1]
        self.band2 = band_dict[iso_band2]


class DESnEuclidData(DESData, EuclidData):
    def __init__(self, merged_data, survey='', coord_choice='DES',**kwargs):
        DESData.__init__(self, data=merged_data, survey=survey,**kwargs)
        EuclidData.__init__(self, merged_data, survey=survey)

        if coord_choice=='DES':
            self.ra = merged_data['alphawin_j2000']
            self.dec = merged_data['deltawin_j2000']
        else:
            self.ra = merged_data['RIGHT_ASCENSION']
            self.dec = merged_data['DECLINATION']
        self.coord_choice = coord_choice
        self.release = survey
        self.survey = survey
  
    def apply_mask(self, mask):
        ## takes in a mask, applies it to the df, then returns another Data object
        new_data = self.data[mask]
        return DESnEuclidData(new_data, survey=self.survey, coord_choice=self.coord_choice)

    def clean(self, des_bands=None, euclid_flags=None, euclid_bands=None, fwhm_limit=1.5, **kwargs):
        '''
        kwargs = euclid_flags, euclid_bands, fwhm_limit
        '''
        mask = masks_and_filters.clean_des(self.data)
        mask &= masks_and_filters.clean_euclid(self.data,flags=euclid_flags,bands=euclid_bands,fwhm_limit=fwhm_limit)
        return mask

    def iso_band_initialize(self, iso_band1, iso_band2):
        band_dict = {'g' : self.g, 'r' : self.r, 'i' : self.i, 'z' : self.z, 'y' : self.y,
                    'I' : self.VIS, 'Y' : self.Y, 'J' : self.J, 'H' : self.H}
        self.band1 = band_dict[iso_band1]
        self.band2 = band_dict[iso_band2]
        

class Peak():
    def __init__(self, results_T, hist, hist_smooth, iso_starsData, noniso_starsData, iso, SearchRegion):
        #results_T = ra_peak, dec_peak, r_peak, sig_peak, distance_modulus, n_obs_peak, n_obs_half_peak, n_model_peak
        self.ra = results_T[0]
        self.dec = results_T[1]
        self.r = results_T[2]
        self.sig = results_T[3]
        self.distance_modulus = results_T[4]
        self.distance = projector.distanceModulusToDistance(results_T[4])
        self.samesig_duplicates = []
        self.n_obs = results_T[5]
        self.n_obs_half = results_T[6]
        self.n_model = results_T[7]
        self.isofiltered_hist = hist
        self.isofiltered_histsmooth = hist_smooth
        try:
            self.id = f'{round(self.sig,5)}_{round(self.ra,5)}_{round(self.dec,5)}_{int(self.distance)}'
        except:
            self.id = np.nan
        self.member_candidates = iso_starsData
        self.iso_stars = iso_starsData
        self.noniso_stars = noniso_starsData
        self.iso = iso
        self.region = SearchRegion

    def stars_within_the_radius(self, starsData=None, outer_r=0, scale=0, inner_r = None, set_attr = True):
        '''
        scale is to rescale the radius to allow to be more inclusive
        '''
        if starsData is None:
            starsData = self.iso_stars
        angsep = projector.angsep(starsData.ra, starsData.dec, self.ra, self.dec)
        if outer_r != 0:
            sep = outer_r
        elif scale != 0:
            sep = self.r*scale
        radius_mask = (angsep <= sep)
        if inner_r is not None:
            radius_mask &= (angsep >= inner_r)
        try:
            member_candidates = starsData.apply_mask(radius_mask)
        except:
            member_candidates = Data(starsData.data[radius_mask])
        print(f'number of the stars within {sep} deg of center = ', len(member_candidates.data))
        if set_attr==True:
            print(f'set member candidates to be within {sep} deg of center')
            self.member_candidates = member_candidates
        return member_candidates
        
    def diagnostic_plots(self, iso_background_stars, noniso_background_stars, all_background_stars,
                         Region,
                         save_dir, data_dir, 
                         n_plots = 6, preload=True, save=True, cutouts=True):
        '''
        stars_to_plot - list
        n plots has to be even with this logic I suppose (probably 4 or 6)
        will add axes with shape (2, n_plots/2)
        '''
        near_r = 4 #arcmin
        annuli_r = [20,20.4] #arcmin
        iso_near_stars = self.stars_within_the_radius(starsData=iso_background_stars, outer_r=near_r/60, set_attr = False)
        iso_near_stars.label = f'Isochrone-filtered stars within {near_r} arcmin'
        iso_near_stars.color = iso_background_stars.color
        iso_near_stars.r_arcmin = near_r
        noniso_near_stars = self.stars_within_the_radius(starsData=noniso_background_stars, outer_r=near_r/60, set_attr = False)
        noniso_near_stars.label = f'Non-filtered stars within {near_r} arcmin'
        noniso_near_stars.color = noniso_background_stars.color
        noniso_near_stars.r_arcmin = near_r
        all_annuli_stars = self.stars_within_the_radius(starsData=all_background_stars, outer_r=annuli_r[1]/60, inner_r = annuli_r[0]/60, set_attr = False)
        all_annuli_stars.label = f'All stars within {annuli_r[0]}<= r <= {annuli_r[1]} arcmin'
        all_annuli_stars.color = all_background_stars.color
        all_annuli_stars.r_arcmin = annuli_r
        #could see if the color attribute is retained when applying a mask

        n_cols = int(n_plots/2)
        fig = plt.figure(figsize=(12,8))
        spec = gridspec.GridSpec(ncols=n_cols, nrows=2, figure=fig)
        # isochrone plot with just the member_candidates
        plotting_functions.smooth_stellardensity(self, Region, ax=fig.add_subplot(spec[0,0]),legend=True)
        plotting_functions.candidates_v_background(self, iso_near_stars, noniso_near_stars, ax=fig.add_subplot(spec[0,1]), legend=True)
        plotting_functions.density_v_r(self, [iso_background_stars, noniso_background_stars], ax=fig.add_subplot(spec[0,2]),legend=True, mode='annulus')

        iso_plot_dict1 = {noniso_near_stars.label : {'data':(noniso_near_stars.band1,noniso_near_stars.band2),'markers':[5,noniso_near_stars.color]},
                          iso_near_stars.label : {'data':(iso_near_stars.band1,iso_near_stars.band2),'markers':[5,iso_near_stars.color]}}
        mem_candidates = self.member_candidates
        if type(mem_candidates)==Data:
            pass
        else:
            iso_plot_dict1[f'Member candidates (iso stars within {self.r*60} arcmin)'] = {'data':(mem_candidates.band1,mem_candidates.band2),'markers':[15,mem_candidates.color]}
        plotting_functions.isochrone_plot([self.iso], iso_plot_dict1,
                                           legend=True, colorbar=False, x_lim = (-1,1), y_lim = (26,16),
                                           ax = fig.add_subplot(spec[1,0]), save = False)
        
        iso_plot_dict2 = {all_annuli_stars.label : {'data':(all_annuli_stars.band1,all_annuli_stars.band2),'markers':[5,all_annuli_stars.color]}}
        plotting_functions.isochrone_plot([self.iso], iso_plot_dict2,
                                           legend=True, colorbar=False, x_lim = (-1,1), y_lim = (26,16),
                                           ax = fig.add_subplot(spec[1,1]), save = False)
        # if by some miracle that all works, can add a Hess diagram 

        fig.suptitle(f"Peak at {round(self.ra,2)},{round(self.dec,2)} deg, r = {round(self.r*60)} arcmin, dist mod = {round(self.distance_modulus,2)} ({int(self.distance)} kpc), {round(self.sig,2)} sigma", y=1, fontsize=12)
        fig.tight_layout()
        if save == True:
            save_dir = save_dir + f'/diagnostics'
            if not os.path.exists(save_dir):
                os.mkdir(save_dir)
            fig.savefig(save_dir + f'/{self.id}.png',dpi=300, bbox_inches = "tight")
        print('saved to ', save_dir + f'/{self.id}.png')
        plt.close()

        # make a separate cutout plot, when I'm ready
        if cutouts==True:
            fig = plt.figure(figsize=(8,8))
            cutout_radius_deg = 0.05
            cutout_radius_arcsec = cutout_radius_deg*3600 #r in deg, convert to arcsec

            cutout_radii = [cutout_radius_arcsec, 120, 60] # this cutout radius is in arcsec
            euclid_file_base = f'{self.ra}_{self.dec}'
            for r in cutout_radii:
                euclid_file = euclid_file_base + f'_{r}arcsec'
                if utils.check_if_query(euclid_file, preload)==True:
                    print(f'Check tells me to download Euclid image for {r}arcsec')
                    try:
                        plotting_functions.saveEuclidCutout(euclid_file, self.ra, self.dec, 
                                                            cutout_radius = r)
                        plotting_functions.plotCutout(euclid_file, euclid_name.replace('_',' ').upper(), Peak=self,
                                                legend=False,subplot=spec[1,1],fig=fig)
                        print('successfully plotted')
                        break
                    except:
                        print('exception in the loop')
                        continue    
                else:
                    print(f'Check tells me to NOT download Euclid image for {r}arcsec')
                    plotting_functions.plotCutout(euclid_file, euclid_name.replace('_',' ').upper(), Peak=self,
                                                legend=False,subplot=spec[1,1],fig=fig)
                    break
            try:
                #this cutout radius is in deg
                des_file_path = plotting_functions.saveDESCutout(self.ra, self.dec, radius = 0.1)
                plotting_functions.plotCutout(des_file_path, des_name.upper(), Peak=self,
                                              flip_x=True,subplot=spec[1,2],fig=fig)
            except:
                pass
            ## eventually add LSST cutout

            if save == True:
                fig.savefig(save_dir + f'/{self.id}_cutout.png',dpi=300, bbox_inches = "tight")
                print('cutout saved to ', save_dir + f'/{self.id}_cutout.png')
            plt.close()
        
        

    
#Below methods are to help with formatting things~~~~~~~~~~~~~~~~~~~~~~~
    def make_list(self):
        if len(self.samesig_duplicates)!=0:
            distance = [peak['distance'] for peak in self.samesig_duplicates]
            dist_mod = [peak['distance modulus'] for peak in self.samesig_duplicates]
        else:
            distance = [self.distance]
            distance = [self.distance_modulus]
        values_list = [self.id, self.ra, self.dec, 
                       self.r, self.sig, 
                       distance, distance_modulus, 
                       self.n_obs, self.n_obs_half, self.n_model]
        return values_list

    def make_tuple(self):
        if len(self.samesig_duplicates)!=0:
            distance = [peak['distance'] for peak in self.samesig_duplicates]
            distance_modulus = [peak['distance modulus'] for peak in self.samesig_duplicates]
        else:
            distance = [self.distance]
            distance_modulus = [self.distance_modulus]
        return self.id, self.ra, self.dec, self.r, self.sig, f'{distance}', f'{distance_modulus}', self.n_obs, self.n_obs_half, self.n_model
        
    def list_labels(self, return_type = 'tuple'):
        if return_type == 'tuple':
            labels = ('peak_id', 'ra','dec','r','sig','distance','distance_modulus', 'n_obs', 'n_obs_half', 'n_model')
        elif return_type == 'list':
            labels = ['peak_id', 'ra','dec','r','sig','distance','distance_modulus', 'n_obs', 'n_obs_half', 'n_model']
        elif return_type == 'tuple units':
            labels = ('peak_id','ra_deg','dec_deg','r_deg','sig','distance_kpc','distance_modulus', 'n_obs', 'n_obs_half', 'n_model')
        elif return_type == 'list units':
            labels = ['peak_id','ra_deg','dec_deg','r_deg','sig','distance_kpc','distance_modulus', 'n_obs', 'n_obs_half', 'n_model']
        elif return_type == 'tuple units dtype':
            labels = (('peak_id',str),('ra_deg','f8'),('dec_deg','f8'),('r_deg','f8'),('sig','f8'),('distance_kpc','U'),('distance_modulus','U'), ('n_obs','f8'), ('n_obs_half','f8'), ('n_model','f8'))
        elif return_type == 'list units dtype':
            labels = [('peak_id',str),('ra_deg','f8'),('dec_deg','f8'),('r_deg','f8'),('sig','f8'),('distance_kpc','U'),('distance_modulus','U'), ('n_obs','f8'), ('n_obs_half','f8'), ('n_model','f8')]
        else:
            print('only tuple or list supported')
        return labels
        


        
'''
class LSSTnEuclidData(LSSTData):
    def __init__(self, data, lsst_survey, euclid_survey, field):
        super(LSSTnEuclidData, self).__init__(data, lsst_survey, field)
        self.euclid_survey = euclid_survey
        
        ## coordinates
        self.euclid_ra = data['right_ascension']
        self.euclid_dec = data['declination']
    
        ## Euclid bands (flux given in mu_Jy)
        num = 2 #as suggested in Zerjal et al
        #convert fluxes to nJy, that's what the flux -> mag functions assume
        self.VIS = Band(data[f'FLUX_VIS_{num}FWHM_APER'.lower()]*(10**3), 
                        data[f'FLUXERR_VIS_{num}FWHM_APER'.lower()]*(10**3),
                        'VIS')
        self.H = Band(data[f'FLUX_H_{num}FWHM_APER'.lower()]*(10**3), 
                      data[f'FLUXERR_H_{num}FWHM_APER'.lower()]*(10**3),
                      'H')
        self.Y = Band(data[f'FLUX_Y_{num}FWHM_APER'.lower()]*(10**3), 
                      data[f'FLUXERR_Y_{num}FWHM_APER'.lower()]*(10**3),
                      'Y')
        self.J = Band(data[f'FLUX_J_{num}FWHM_APER'.lower()]*(10**3), 
                      data[f'FLUXERR_J_{num}FWHM_APER'.lower()]*(10**3),
                      'J')
        #then because I have so many functions already defined, some retroactive definitions:
        self.VIS_mag = self.VIS.mag
        self.VIS_magerr = self.VIS.magerr
        self.H_mag = self.H.mag
        self.H_magerr = self.H.magerr
        self.Y_mag = self.Y.mag
        self.Y_magerr = self.Y.magerr
        self.J_mag = self.J.mag
        self.J_magerr = self.J.magerr
        
        ## morphology
        self.pointlikeprob = data['point_like_prob']
        self.ellipticity = data['ellipticity']
        self.mumax_minus_mag = self.data['mumax_minus_mag']
        
    def apply_mask(self, mask):
        ## takes in a mask, applies it to the df, then returns another Data object
        new_data = self.data[mask]
        return LSSTnEuclidData(new_data, self.lsst_survey, self.euclid_survey, self.tract)
'''


    

