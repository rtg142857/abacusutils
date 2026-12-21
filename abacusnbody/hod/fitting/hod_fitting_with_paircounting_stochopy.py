# Fits an HOD to observational data.
# Mostly borrowed from Alex Smith's FastHodFitting
# and modified to work with Flamingo and the LRG/ELG/QSO tracers.

import yaml
import numpy as np
import time

from abacusnbody.hod.flamingo_hod import FlamingoHOD

from abacusnbody.hod.fitting.setup_paircounting_fitting import *

from stochopy.optimize import minimize

#nthread = 64 # For debugging

def fit_HOD(path_config_filename, save_chains=False):
    # Initialise the fitting using emcee
    # Use a different function to actually do the fit (modularity)
    # Print to files: the updated parameters, an image of the HODs, the final fit to the wp (text and image), the errors in fitting to the wp (text and image)
    config = yaml.safe_load(open(path_config_filename))
    run_params = yaml.safe_load(open(config["Paths"]["params_path"]))
    fitting_params = config["fitting_params"]
    sim_params = config['sim_params']
    Labels = config["Labels"]
    subsample_dir = sim_params["subsample_dir"]
    sim_label = Labels["sim_label"]
    target_dict_path = fitting_params["target_dict_path"]
    paircount_path = fitting_params["paircounts_save_path"] + sim_label + "/"
    boxsize = config["Params"]["L"] * run_params["Cosmology"]["h"]

    tracer_flags = config["HOD_params"]["tracer_flags"]
    tracer_list = []
    for tracer_type in ["LRG", "ELG", "QSO"]:
        if tracer_flags[tracer_type] == True:
            tracer_list.append(tracer_type)

    clustering_params = config["clustering_params"]
    bin_params = clustering_params["bin_params"]
    rpbins = np.logspace(bin_params["logmin"], bin_params["logmax"], bin_params["nbins"] + 1)
    rpcent = np.sqrt(rpbins[1:] * rpbins[:-1])
    i0 = np.count_nonzero(rpcent < 0.8)
    i1 = 24 - np.count_nonzero(rpcent > 50)
    i0, i1 = 10, 20 #12, 20
    #i0, i1 = 3, 18 # these are the lower and upper bounds for which wp values are going to be fit
    target_wp, target_jackknife_inverse = get_target_dicts(target_dict_path, tracers=tracer_list, wp_limit=(i0, i1))
    target_ngal = get_target_number_density(tracers=tracer_list)

    print("Loading precomputed things...")
    paircounts = load_paircounts(paircount_path)
    other_stuff_dict_here = make_other_stuff_dict(boxsize=boxsize, num_sat_parts=3, subsample_dir=subsample_dir, sim_label=sim_label, HOD_param_dict=config["HOD_params"])
    param_set = Params(tracer_list=tracer_list)

    nwalkers = fitting_params["nwalkers"]
    num_steps = fitting_params["num_steps_optimising"]

    start_time = time.time()

    OptimizeResult = sample_chain(target_wp_dict=target_wp,
                           target_jackknife_inverse_dict=target_jackknife_inverse,
                           target_ngal_dict=target_ngal,
                           paircounts=paircounts,
                           param_set=param_set,
                           clustering_parameters=clustering_params,
                           other_stuff_dict_here=other_stuff_dict_here,
                           nwalkers=nwalkers,
                           num_steps=num_steps,
                           wp_limit=(i0, i1))
    end_time = time.time()
    print("fitting took ", end_time - start_time, " seconds", flush=True)

    print("Optimization done", flush=True)
    best_fit = OptimizeResult["x"]
    print("Best params:")#, best_fit, flush=True)
    param_set.print_hod_values(best_fit)
    print("Chi squared:", OptimizeResult["fun"], flush=True)
    print("Iterations:", OptimizeResult["nit"], flush=True)
    print("Successful:", OptimizeResult["success"], flush=True)
    print("Final chi^2 calculations:")
    chi2 = log_probability(best_fit, paircounts, param_set, target_wp, target_jackknife_inverse, target_ngal, other_stuff_dict_here, clustering_params, minimise=True, wp_limit=(i0, i1), verbose=True)
    # print("Chi^2 calculations from best value found previously:")
    # x0 = [1.27314746e+01, 1.37869038e+01, 7.37897281e-02, 1.35030823e+00,
    #    2.94064664e+00, 4.93588538e-01, 6.70849996e+01, 1.18648813e+01,
    #    2.80654619e-01, 4.97620174e+00, 1.15249929e+01, 2.23047182e-02,
    #    5.46581661e+00, 1.42474565e+01, 1.48874045e+01, 9.64330200e-01,
    #    1.96001803e-01, 5.42685958e-01, 9.00385209e-01]
    # chi2 = log_probability(x0, paircounts, param_set, target_wp, target_jackknife_inverse, target_ngal, other_stuff_dict_here, clustering_params, minimise=True, wp_limit=(i0, i1), verbose=True)
    # print(f"chi^2 of that best shot: {chi2}")
    print("Output message:", OptimizeResult["message"], flush=True)

    model = "AB_"
    temp_stuff = "/cosma8/data/dp004/dc-mene1/abacusutils/scripts/hod/output/temp_stuff/"
    npart = get_npart(best_fit, param_set, other_stuff_dict_here)
    wp_dict_pair = get_wp(best_fit, paircounts, param_set, npart, other_stuff_dict_here, clustering_params)
    np.save(temp_stuff + model + "pair_wp_LRG_LRG.npy", wp_dict_pair["LRG_LRG"])
    np.save(temp_stuff + model + "pair_wp_LRG_ELG.npy", wp_dict_pair["LRG_ELG"])
    np.save(temp_stuff + model + "pair_wp_ELG_ELG.npy", wp_dict_pair["ELG_ELG"])
    np.save(temp_stuff + model + "pair_wp_ELG_QSO.npy", wp_dict_pair["ELG_QSO"])
    np.save(temp_stuff + model + "pair_wp_LRG_QSO.npy", wp_dict_pair["LRG_QSO"])
    np.save(temp_stuff + model + "pair_wp_QSO_QSO.npy", wp_dict_pair["QSO_QSO"])

    print("Saving output...", flush=True)
    save_path = fitting_params["sampler_save_path"]
    np.save(save_path+"stoch_xall.npy", OptimizeResult["xall"])
    np.save(save_path+"stoch_funall.npy", OptimizeResult["funall"])

    print("Saving HOD values...", flush=True)
    M_h = np.logspace(10, 16, 90)
    hod_values = get_hod_values_given_parameters_with_incompleteness(M_h, best_fit, param_set=param_set, other_stuff_dict_here=other_stuff_dict_here, conformity=True)
    ELG_sat_conformity = hod_values["ELG_sat_conformity"]
    for key, val in hod_values.items():
        np.save(save_path + key + ".npy", val)

    print("Plotting HODs...")
    plot_HODs(save_path+"HODs.png", M_h, hod_values, tracer_list, ELG_sat_conformity=ELG_sat_conformity)

    print("Plotting wps...", flush=True)
    plot_wp(save_path+"wps.png", hod_params=best_fit, param_set=param_set, paircounts=paircounts,
            target_wp=target_wp, target_jackknife_inverse=target_jackknife_inverse, other_stuff_dict_here=other_stuff_dict_here, clustering_params=clustering_params, wp_limit=(i0, i1))

    return best_fit

def sample_chain(target_wp_dict: dict, target_jackknife_inverse_dict: dict, target_ngal_dict: dict, paircounts: dict, param_set: Params, clustering_parameters: dict, other_stuff_dict_here: dict, nwalkers: int, num_steps: int, wp_limit=(0, 24)):

    method = "cmaes"
    bounds = param_set.prior_bounds
    match method:
        case "cmaes":
    #         x0 = [1.27314746e+01, 1.37869038e+01, 7.37897281e-02, 1.35030823e+00, 2.94064664e+00, 
    #    4.93588538e-01, 1.18648813e+01, 2.80654619e-01, 4.97620174e+00, 1.15249929e+01, 2.23047182e-02, 5.46581661e+00,
    #    1.42474565e+01, 1.48874045e+01, 9.64330200e-01, 1.96001803e-01, 5.42685958e-01]
    #         x0 = [12.71631964, 13.80127516,  0.03398003,  1.37542625,  0.47764538,
    #    14.52401744, 15.83453532,  1.03107951,  0.11468305,  0.32196389]
            x0 = [12.72959237, 13.88229675,  0.08054213,  1.60747791,  0.47599498,
        0.97994208, 11.47487057,  0.52361089,  0.58527631, 14.69007607,
       10.08069049,  0.68755412,  0.60683426, 14.57291737, 15.87396005,
        1.04244335,  0.6491427 ,  0.14846743,  0.16160012]
#             x0 = [12.72339064, 13.85313163,  0.0320867,   1.5150574,   0.4982877,  14.81732184,
#  15.99788287,  1.09115408,  0.473602,    0.16144439,  0.22033257] 
            
            # alt_x0 = param_set.get_initial_params(positions=1)
        case "cpso":
            x0 = None#get_priors(type=) # trying without 
        case "de":
            x0 = None
    minimum = True

    print("Running optimisation...", flush=True)
    OptimizeResult = minimize(log_probability, bounds, x0=x0, method=method,
                              args=(paircounts, param_set, target_wp_dict, target_jackknife_inverse_dict, target_ngal_dict, other_stuff_dict_here, clustering_parameters, minimum, wp_limit),
                              options={"maxiter": num_steps, "popsize": nwalkers, "sigma": 0.01, "seed": 0, "return_all": True, "workers": -1})

    return OptimizeResult

def plot_HODs(save_path, M_h, hod_values, tracers, ELG_sat_conformity=None):
    import matplotlib.pyplot as plt
    tracer_cols = {"LRG": "black", "ELG": "green", "QSO": "orange"}
    for tracer in tracers:
        cen = hod_values[tracer+"_cen"]
        sat = hod_values[tracer+"_sat"]
        plt.loglog(M_h, cen, color=tracer_cols[tracer], label=tracer+" cen")
        plt.loglog(M_h, sat, color=tracer_cols[tracer], linestyle='dashed', label=tracer+" sat")
        if tracer == "ELG" and ELG_sat_conformity is not None:
            plt.loglog(M_h, ELG_sat_conformity, color=tracer_cols["ELG"], linestyle='dotted', label=tracer+" sat (conformity)")
        plt.ylim(10**-3, 10**3)
        plt.legend()
    plt.savefig(save_path)

def plot_wp(save_path, hod_params, param_set, paircounts, target_wp, target_jackknife_inverse, other_stuff_dict_here, clustering_params, wp_limit=(0, 24)):
    import matplotlib.pyplot as plt

    npart = get_npart(hod_params, param_set, other_stuff_dict_here)
    wp_dict = get_wp(hod_params, paircounts, param_set, npart, other_stuff_dict_here, clustering_params)

    bin_params = clustering_params["bin_params"]
    rpbins = np.logspace(bin_params["logmin"], bin_params["logmax"], bin_params["nbins"] + 1)
    rpcent = np.sqrt(rpbins[1:] * rpbins[:-1])

    label_dict = {"0_0": "LRG_LRG", "0_1": "ELG_ELG", "0_2": "QSO_QSO", "1_0": "LRG_ELG", "1_1": "LRG_QSO", "1_2": "ELG_QSO"}

    # i0 = 5 # 
    # i1 = np.size(target_wp["LRG_LRG"])
    i0, i1 = wp_limit

    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    for y in range(2):
        for x in range(3):
            yx_label = str(y)+"_"+str(x)
            rwp_flamingo = rpcent * wp_dict[label_dict[yx_label]]
            axs[y, x].plot(rpcent[i0:i1], rwp_flamingo[i0:i1], "-b", label="Fit mocks")

            rwp_data = rpcent[i0:i1] * target_wp[label_dict[yx_label]]
            rwp_error_mat = np.linalg.inv(target_jackknife_inverse[label_dict[yx_label]])
            rwp_error = np.sqrt(np.diagonal(rwp_error_mat)) * rpcent[i0:i1]
            axs[y, x].errorbar(rpcent[i0:i1], rwp_data, yerr=rwp_error, color="orange", label=f"Data ("+label_dict[yx_label]+")")
            #axs[y, x].plot(rpcent[:i0], rwp_data[:i0], marker="o", color="black", label="Data (unused)")
            axs[y, x].set_xscale('log')
            axs[y, x].set_xlabel("$r_p$ (Mpc/$h$)")
            axs[y, x].set_ylabel("$w_pr_p$ (Mpc/$h)^2$")
            axs[y, x].legend()

            # if y == 0 and x == 2: # QSO_QSO
            #     axs[y, x].set_ylim([-50, 250])

    plt.savefig(save_path)