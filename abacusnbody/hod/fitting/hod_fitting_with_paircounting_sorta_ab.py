# Fits an HOD to observational data.
# Mostly borrowed from Alex Smith's FastHodFitting
# and modified to work with Flamingo and the LRG/ELG/QSO tracers.

import yaml
import numpy as np
import time
import math
from scipy.optimize import minimize_scalar

from abacusnbody.hod.flamingo_hod import FlamingoHOD
import abacusnbody.hod.fitting.paircounting as paircounting
from abacusnbody.hod.fitting.setup_paircounting_fitting import make_other_stuff_dict, get_wp, get_npart
from abacusnbody.hod.fitting.setup_paircounting_fitting import log_probability as log_probability_HOD
from abacusnbody.hod.fitting.params import Params
from stochopy.optimize import minimize
from pycorr import TwoPointCorrelationFunction, twopoint_estimator

nthread = 128 # For debugging

def fit_HOD(path_config_filename, NFW_draw, save_chains=False):
    # Initialise the fitting using emcee
    # Use a different function to actually do the fit (modularity)
    # Print to files: the updated parameters, an image of the HODs, the final fit to the wp (text and image), the errors in fitting to the wp (text and image)
    config = yaml.safe_load(open(path_config_filename))
    fitting_params = config["fitting_params"]
    tracer_list = ["LRG", "ELG", "QSO"]
    i0, i1 = 12, 20

    target_dict_path = fitting_params["target_dict_path"]
    target_wp, target_jackknife_inverse = get_target_dicts(target_dict_path, tracers=tracer_list, wp_limit=(i0, i1))
    target_ngal = get_target_number_density(tracers=tracer_list)
    nwalkers = fitting_params["nwalkers"]
    num_steps = fitting_params["num_steps_optimising"]
    run_params = yaml.safe_load(open(config["Paths"]["params_path"]))
    boxsize = config["Params"]["L"] * run_params["Cosmology"]["h"]

    clustering_params = config["clustering_params"]

    HOD_params_list = np.array([12.71640860698368, 13.871056239607789, 0.029465757962274353, 1.5872218619080192, 0.4992226216105564,
                    0.9411729696544535, 11.402841884350932, 0.0553886035416995, 0.7470942942856376, 13.000820394704112, 10.000654195011617, 0.5116593869240895, 65.75868062586942,
                    14.722956054431767, 15.999447827435503, 1.0662610726965838, 0.5213767659281989, 0.17531635198702045, 0.20453152785347317])
    
    newBall = FlamingoHOD(path_config_filename)
    other_stuff_dict_here = make_other_stuff_dict(boxsize, num_sat_parts=3, subsample_dir=config["sim_params"]["subsample_dir"], sim_label=config["Labels"]["sim_label"], HOD_param_dict=config["HOD_params"])

    # oned_fit(newBall=newBall,
    #                               path_config_filename=path_config_filename,
    #                               HOD_params_list=HOD_params_list,
    #                               other_stuff_dict_here=other_stuff_dict_here,
    #                         target_wp_dict=target_wp,
    #                        target_jackknife_inverse_dict=target_jackknife_inverse,
    #                        target_ngal_dict=target_ngal,
    #                        boxsize=boxsize,
    #                        clustering_parameters=clustering_params,
    #                        NFW_draw=NFW_draw,
    #                        wp_limit=(i0, i1))

    # print("Fitting...", flush=True)

    # OptimizeResult = sample_chain(newBall=newBall,
    #                               path_config_filename=path_config_filename,
    #                               HOD_params_list=HOD_params_list,
    #                               other_stuff_dict_here=other_stuff_dict_here,
    #                         target_wp_dict=target_wp,
    #                        target_jackknife_inverse_dict=target_jackknife_inverse,
    #                        target_ngal_dict=target_ngal,
    #                        boxsize=boxsize,
    #                        clustering_parameters=clustering_params,
    #                        nwalkers=nwalkers,
    #                        num_steps=num_steps,
    #                        NFW_draw=NFW_draw,
    #                        wp_limit=(i0, i1))

    # print("Optimization done", flush=True)
    # best_fit = OptimizeResult["x"]
    # print("Best params:")#, best_fit, flush=True)
    # print(best_fit)
    # print("Chi squared:", OptimizeResult["fun"], flush=True)
    # print("Iterations:", OptimizeResult["nit"], flush=True)
    # print("Successful:", OptimizeResult["success"], flush=True)
    # print("Output message:", OptimizeResult["message"], flush=True)

    output_wps(newBall, path_config_filename, HOD_params_list, other_stuff_dict_here, target_wp, target_jackknife_inverse,
               target_ngal, boxsize, clustering_params, NFW_draw, wp_limit=(i0, i1))

    return

def output_wps(newBall, path_config_filename, HOD_params_list, other_stuff_dict_here, target_wp_dict, target_jackknife_inverse_dict,
               target_ngal_dict, boxsize, clustering_parameters, NFW_draw, wp_limit):
    AB_params = [ 0.04286176, -0.09914611]
    log_probability_wrapper(AB_params, newBall, path_config_filename, HOD_params_list, other_stuff_dict_here,
                            target_wp_dict, target_jackknife_inverse_dict, target_ngal_dict, boxsize,
                            clustering_parameters, NFW_draw, wp_limit)

def sample_chain(newBall, path_config_filename, HOD_params_list, other_stuff_dict_here, target_wp_dict: dict, target_jackknife_inverse_dict: dict, target_ngal_dict: dict, boxsize, clustering_parameters: dict, nwalkers: int, num_steps: int, NFW_draw, wp_limit=(0, 24)):

    method = "cmaes"
    bounds = np.array([[-1.0,1.0],[-1.0,1.0]])
    x0 = [ 0.05019645, -0.09395088]

    ######### LINEAR VERSION ##################
    # best_fit_cmaes = np.array([ 0.04939243, -0.09244603])
    # fun = lambda x: log_probability_wrapper(best_fit_cmaes * x, newBall, path_config_filename, HOD_params_list, other_stuff_dict_here, target_wp_dict, target_jackknife_inverse_dict, target_ngal_dict, boxsize, clustering_parameters, NFW_draw, wp_limit)
    # best_1d = minimize_scalar(fun, bracket=(-1, 1, 2), method="Brent")
    #print(f"Best 1D fit: {best_1d} * {best_fit_cmaes} = {best_1d * best_fit_cmaes}")

    ########## 2D VERSION ######################
    print("Running optimisation...", flush=True)
    OptimizeResult = minimize(log_probability_wrapper, bounds, x0=x0, method=method,
                              args=(newBall, path_config_filename, HOD_params_list, other_stuff_dict_here, target_wp_dict, target_jackknife_inverse_dict, target_ngal_dict, boxsize, clustering_parameters, NFW_draw, wp_limit),
                              options={"maxiter": num_steps, "popsize": nwalkers, "seed": 0, "sigma": 0.01, "return_all": True, "workers": 1})
    return OptimizeResult

def log_probability_wrapper(AB_params, newBall: FlamingoHOD, path_config_filename, HOD_params_list, other_stuff_dict_here, target_wp_dict, target_jackknife_inverse_dict, target_ngal_dict, boxsize, clustering_parameters, NFW_draw, wp_limit):
    # First paircount with the given AB, then optimise the HOD parameters for log_probability
    if params_inside_priors(AB_params):
        newBall.update_AB_params(AB_params, bias_type="ELG_env")
        mock_dict = newBall.run_hod(newBall.tracers, True, want_nfw=True, NFW_draw=NFW_draw, write_to_disk=False, Nthread=nthread, verbose=False, tabulation_mock=True, seed=42)
        paircounts = paircounting.get_paircounts(path_config_filename=path_config_filename, tracer_mock = mock_dict, Nthread=nthread, save=False, verbose=False)
        paircounts["censat_2halo_ELGauto"] = paircounts["censat_full_ELGauto"] - paircounts["censat_1halo_ELGauto"]
        paircounts["censat_2halo_ELGcross"] = paircounts["censat_full_ELGcross"] - paircounts["censat_1halo_ELGcross"]
        param_set = Params(tracer_list=["LRG", "ELG", "QSO"])
        
        print(f"Finding optimal HOD params for AB params {AB_params}...", flush=True)
        bounds = param_set.prior_bounds
        # x0 = [12.71640860698368, 13.871056239607789,  0.029465757962274353,  1.5872218619080192,  0.4992226216105564,
        # 0.941172, 11.402841,  0.0553886,  0.7470942, 13.00082, 10.000654,  0.51165938,  65.75868,
        # 14.72295, 15.999447, 1.066261,  0.521376,  0.175316,  0.20453152]
        x0 = [1.27157381e+01, 1.38455659e+01, 2.25713375e-02, 1.49091726e+00,
                4.85481547e-01, 9.99971072e-01, 1.17702792e+01, 3.83234520e-02,
                1.22484364e-01, 1.59999586e+01, 1.26847242e+01, 3.09330598e-01,
                5.42501044e+01, 1.45114060e+01, 1.59638771e+01, 1.01955939e+00,
                5.82971161e-01, 2.45698284e-01, 1.60284404e-01]

        minimise=True
        OptimizeResult = minimize(log_probability_HOD, bounds, x0=x0, method="cmaes",
                                  args=(paircounts, param_set, target_wp_dict, target_jackknife_inverse_dict, target_ngal_dict, other_stuff_dict_here, clustering_parameters, minimise, wp_limit),
                              options={"maxiter": 300, "popsize": 64, "seed": 0, "sigma": 0.01, "return_all": True, "workers": -1})
        x = OptimizeResult["x"]
        print(f"Best params: {x}", flush=True)
        lp = OptimizeResult["fun"]
        print(f"Log probability: {lp}", flush=True)

        print(f"Original best params: {x0}", flush=True)
        print(f"Original log prob: {log_probability_HOD(x0, paircounts, param_set, target_wp_dict, target_jackknife_inverse_dict, target_ngal_dict, other_stuff_dict_here, clustering_parameters, minimise, wp_limit)}")

        model = "AB_"
        temp_stuff = "/cosma8/data/dp004/dc-mene1/abacusutils/scripts/hod/output/temp_stuff/"
        npart = get_npart(x, param_set, other_stuff_dict_here)
        wp_dict_pair = get_wp(x, paircounts, param_set, npart, other_stuff_dict_here, clustering_parameters)
        np.save(temp_stuff + model + "pair_wp_LRG_LRG.npy", wp_dict_pair["LRG_LRG"])
        np.save(temp_stuff + model + "pair_wp_LRG_ELG.npy", wp_dict_pair["LRG_ELG"])
        np.save(temp_stuff + model + "pair_wp_ELG_ELG.npy", wp_dict_pair["ELG_ELG"])
        np.save(temp_stuff + model + "pair_wp_ELG_QSO.npy", wp_dict_pair["ELG_QSO"])
        np.save(temp_stuff + model + "pair_wp_LRG_QSO.npy", wp_dict_pair["LRG_QSO"])
        np.save(temp_stuff + model + "pair_wp_QSO_QSO.npy", wp_dict_pair["QSO_QSO"])

        return lp
    else:
        return np.inf


# def oned_fit(newBall, path_config_filename, HOD_params_list, other_stuff_dict_here, target_wp_dict, target_jackknife_inverse_dict, target_ngal_dict, boxsize, clustering_parameters, NFW_draw, wp_limit):
#     best_fit_cmaes = np.array([0.02422136, 0.00035492])
#     #test_value = 2 * best_fit_cmaes

#     fun = lambda x: log_probability(best_fit_cmaes * x, newBall, path_config_filename, HOD_params_list, other_stuff_dict_here, target_wp_dict, target_jackknife_inverse_dict, target_ngal_dict, boxsize, clustering_parameters, NFW_draw, wp_limit)
#     best_1d = minimize_scalar(fun, bracket=(-1, 1, 2), method="Brent")
#     print(best_1d)
    #log_probability(test_value, newBall, path_config_filename, HOD_params_list, other_stuff_dict_here, target_wp_dict, target_jackknife_inverse_dict, target_ngal_dict, boxsize, clustering_parameters, NFW_draw, wp_limit)

# def log_probability(AB_params, newBall: FlamingoHOD, path_config_filename, HOD_params_list, other_stuff_dict_here, target_wp_dict, target_jackknife_inverse_dict, target_ngal_dict, boxsize, clustering_parameters, NFW_draw, wp_limit):
#     if params_inside_priors(AB_params):
#         total_log_prob = 0.0
#         newBall.update_AB_params(AB_params, bias_type="ELG_env")

#         mock_dict = newBall.run_hod(newBall.tracers, True, want_nfw=True, NFW_draw=NFW_draw, write_to_disk=False, Nthread=nthread, verbose=False, tabulation_mock=True, seed=42)
#         paircounts = paircounting.get_paircounts(path_config_filename=path_config_filename, tracer_mock = mock_dict, Nthread=nthread, save=False, verbose=False)
#         paircounts["censat_2halo_ELGauto"] = paircounts["censat_full_ELGauto"] - paircounts["censat_1halo_ELGauto"]
#         paircounts["censat_2halo_ELGcross"] = paircounts["censat_full_ELGcross"] - paircounts["censat_1halo_ELGcross"]
#         param_set = Params(tracer_list=["LRG", "ELG", "QSO"])
#         ngal_dict = get_npart(HOD_params_list, param_set, other_stuff_dict_here)
#         wp_dict = get_wp(HOD_params_list, paircounts, param_set, ngal_dict, other_stuff_dict_here, clustering_parameters, verbose=False)

#         for i1, tr1 in enumerate(newBall.tracers.keys()):
#             Ngal = ngal_dict[tr1]
#             if Ngal == 0 or math.isnan(Ngal):
#                 return np.inf
#             fitting_ngal = Ngal / boxsize**3
#             target_ngal = target_ngal_dict[tr1]
#             total_log_prob += negative_chi_squared_ng_single_tracer(fitting_ngal, target_ngal, tr1)
        
#         for i1, tr1 in enumerate(newBall.tracers.keys()):
#             for i2, tr2 in enumerate(newBall.tracers.keys()):
#                 if i1 <= i2:
#                     #crosscorr or autocorr
#                     fitting_wp = wp_dict[tr1+"_"+tr2]
#                     target_wp = target_wp_dict[tr1+"_"+tr2]
#                     target_jk_inv = target_jackknife_inverse_dict[tr1+"_"+tr2]
#                     total_log_prob += negative_chi_squared_single_tracer(fitting_wp, target_wp, target_jk_inv, wp_limit)
#     else:
#         total_log_prob = -np.inf

#     print(f"Log prob for parameters {AB_params}: {total_log_prob}", flush=True)
#     return total_log_prob * -1 # trying to minimise

def negative_chi_squared_single_tracer(fitting_wp: np.ndarray, target_wp: np.ndarray, target_jackknife_inverse: np.ndarray, wp_limit=(0, 24)):
    i0, i1 = wp_limit
    mock = fitting_wp[i0:i1]
    data = target_wp
    C_matrix = target_jackknife_inverse

    temp = np.matmul(C_matrix, mock-data)
    chi2 = np.dot(mock-data, temp)
    return -chi2

def negative_chi_squared_ng_single_tracer(fitting_ngal, target_ngal, tracer):
    """
    Using the "rather lenient" sigma_n in Eq. 18 in https://arxiv.org/pdf/2110.11412 results in the wp dominating the chi squared
    Which is bad because it wants to push the incompleteness above 100%
    So we drop sigma_n by a factor of 100
    """
    if fitting_ngal < target_ngal:
        sigma_n = 4 * 10 ** (-7) # 4 * 10 ** (-5)
        return -((fitting_ngal - target_ngal) / sigma_n) **2
    else:
        return 0
    
# def negative_chi_squared_central_occupation(hod_params, param_set: Params, other_stuff_dict_here): not relevant with a fixed HOD set
#     tracers = param_set.tracer_list
#     M_h = np.logspace(10, 16, 90) # doesn't need to be the same as in other cases
#     hod_values = get_hod_values_given_parameters_with_incompleteness(M_h, hod_params, param_set, other_stuff_dict_here)

#     cenHOD_sum = np.zeros(len(hod_values["LRG_cen"]))

#     for tracer in tracers:
#         cenHOD_sum += hod_values[tracer+"_cen"]
    
#     amount_greater_than_1 = np.maximum(np.ones(len(cenHOD_sum)), cenHOD_sum) - 1
#     chi2 = np.dot(amount_greater_than_1, amount_greater_than_1) * 10 ** 7 # guess at what works
#     return -chi2

def params_inside_priors(params):
    priors = np.array([[-1.0,1.0],
                [-1.0,1.0],
                # [-1.0,1.0],
                # [-1.0,1.0],
                # [-1.0,1.0],
                # [-1.0,1.0],
                # [-1.0,1.0],
                # [-1.0,1.0]
    ])
    for i in range(len(params)):
        if params[i] <= priors[i][0] or params[i] >= priors[i][1]:
            return False
    return True

# def plot_sampler(sampler: emcee.EnsembleSampler):
#     """
#     Postprocesses a sampler, displays a corner plot of its parameters, and outputs its maximum posterior values
#     """
#     tau = sampler.get_autocorr_time()
#     print("Sampler autocorrelation time (burn in estimate):",tau, flush=True)
#     discard_value = int(3 * np.average(tau))
#     thin_value = int(0.5 * np.average(tau))
#     flat_samples = sampler.get_chain(discard=discard_value, thin=thin_value, flat=True)
#     print("Flattened sampler shape:",flat_samples.shape, flush=True)

    # import corner
    # fig = corner.corner(
    #     flat_samples, labels=labels, truths=[m_true, b_true, np.log(f_true)]
    # )
    # TODO: this

# def max_like_params(sampler):
#     """Get the parameters which provide the maximum likelihood from the sampling"""

#     # Only take after the first 1000 steps to allow burn in
#     flat_samples = sampler.backend.get_chain()[:,:,:]
#     likelihoods = sampler.backend.get_log_prob()[:,:]

#     # Find the maximum likelihood parameter position

#     #print(np.shape(likelihoods))
#     best_param_index1 = np.unravel_index(np.argmax(likelihoods, axis=None), likelihoods.shape)

#     best_params = flat_samples[best_param_index1[0], best_param_index1[1], :]
#     print("best param index:",best_param_index1, flush=True)
#     print("best params:",best_params, flush=True)
#     return best_params

def get_target_dicts(target_dict_path, tracers=["LRG", "ELG", "QSO"], wp_limit=(0, 24)):
    """
    Returns dictionaries indexed by "LRG_LRG", "LRG_ELG", etc.
    One for the wp, one for the jackknife.
    """
    lb, ub=wp_limit
    wp_dict = {}
    inverse_jackknife_dict = {}
    for i1, tr1 in enumerate(tracers):
        for i2, tr2 in enumerate(tracers):
            if i1 <= i2:

                path = target_dict_path + tr1 + "_" + tr2 + ".npy"
                estimator = TwoPointCorrelationFunction.load(path)
                if estimator.shape[0] == 48:
                    estimator = estimator[:(estimator.shape[0] // 2) * 2:2] # getting it to be 24 bins
                sep, wp, cov = twopoint_estimator.project_to_wp(estimator, return_cov=True)
                wp = wp[lb:ub]
                cov = cov[lb:ub, lb:ub]
                cov_inv = np.linalg.inv(cov)
                wp_dict[tr1+"_"+tr2] = wp
                inverse_jackknife_dict[tr1+"_"+tr2] = cov_inv
    return wp_dict, inverse_jackknife_dict

def get_target_number_density(tracers=["LRG", "ELG", "QSO"], source="DESI"):
    """
    Values from eBOSS:
    See page 13 of https://arxiv.org/pdf/2110.11412
    Values from DESI dr3:
    page 10 of https://arxiv.org/pdf/2503.14738 
    """
    numden_dict = {}
    if source == "eBOSS":
        if "LRG" in tracers:
            numden_dict["LRG"] = 1 * 10**(-4)
        if "ELG" in tracers:
            numden_dict["ELG"] = 4 * 10**(-4)
        if "QSO" in tracers:
            numden_dict["QSO"] = 2 * 10**(-5)
    elif source == "DESI":
        if "LRG" in tracers:
            numden_dict["LRG"] = 4 * 10**(-4)
        if "ELG" in tracers:
            numden_dict["ELG"] = 4 * 10**(-4)
        if "QSO" in tracers:
            numden_dict["QSO"] = 2 * 10**(-5)
    return numden_dict

# def initialise_walkers(initial_params_random: bool, num_walkers):
#     """
#     Initialise the positions of the walkers for fitting the HOD parameters
#     Do this randomly within the prior space if initial_params_random=True
#     Else populate in a small region around some provided params
#     """
#     priors = np.array([[10,16],
#                    [10,16],
#                    [0,5],
#                    [0,5],
#                    [0,5],
#                    [10,16],
#                    [10,16],
#                    [0,5],
#                    [0,5],
#                    [0,5],
#                    [10,16],
#                    [10,16],
#                    [0,5],
#                    [0,5],
#                    [0,5]
#     ])

#     mean_priors = np.array([ # Yuan et al.
#         13.3,
#         14.4,
#         0.5,
#         1.0,
#         0.5,
#         13.3,
#         14.4,
#         0.5,
#         1.0,
#         0.5,
#         13.3,
#         14.4,
#         0.5,
#         1.0,
#         0.5
#     ])

#     std_priors = np.array([ # Yuan et al.
#         0.5,
#         0.5,
#         0.2,
#         0.3,
#         0.2,
#         0.5,
#         0.5,
#         0.2,
#         0.3,
#         0.2,
#         0.5,
#         0.5,
#         0.2,
#         0.3,
#         0.2
#     ])

#     initial_params = np.array([
#         13.3,
#         14.4,
#         0.8,
#         1.0,
#         0.4,
#         13.3,
#         14.4,
#         0.8,
#         1.0,
#         0.4,
#         13.3,
#         14.4,
#         0.8,
#         1.0,
#         0.4
#     ])

#     rng = np.random.default_rng(seed=0)

#     pos = np.zeros((num_walkers,np.shape(initial_params)[0]))
#     if (initial_params_random):
#         for i in range(num_walkers):
#             for j in range(np.shape(priors)[0]):
#                 #pos[i,j] = np.random.uniform(priors[j,0],priors[j,1])
#                 pos[i,j] = rng.normal(loc=mean_priors[j], scale=std_priors[j])

#     else:
#         #if len(initial_params)!=np.shape(priors)[0]:
#         #    raise ValueError("Your initial parameter values and priors have different shapes")
#         for i in range(num_walkers):
#             # Populate in a 10% region around parameters provided
#             # Potential to make the size of this region an input variable if necessary
#             pos[i,:] = initial_params*(0.95 + 0.1*np.random.random(np.shape(initial_params)[0]))
#     #print(pos)

#     # Check none of the walkers lie outside the prior space
#     #for i in range(num_walkers):
#     #    for j in range(np.shape(priors)[0]):
#     #        if pos[i,j] < priors[j,0]:
#     #            raise ValueError("Your initial parameter values lie outside the prior space, parameter ",j, " is too low")
#     #        if pos[i,j] > priors[j,1]:
#     #            raise ValueError("Your initial parameter values lie outside the prior space, parameter ",j, " is too high")
#     print(pos, flush=True)
#     return pos