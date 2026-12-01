"""
Created on Wed Aug 20 17:17:11 2025

@author: diane


Plot D-CASCADE extented outputs --> per provenance
total sum, plotted along reach indexes, per provenance

You need to have saved the extended outputs to make these plots.

Choose between:
'Qbi_mob [m^3]':    total volume of sediment leaving a reach per time step (full matrice) (= sediment flux x time step)
'Qbi_tr [m^3]':     total volume of sediment entering a reach per time step (full matrice)

These are the full storing matrice. They have the shape: [time] x array(prov_reach, reach, sed class)
"""


# Libraries
import os

import geopandas as gpd
import matplotlib.cm as cm
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

#---------------------Path to the extended pickle output
path = "..\\cascade_results\\"
name_simu = 'Piave'
name_simu_ext = 'Piave_ext'

#---------------------Path to the input river network (.shp) or (.csv)
path_river_network = "..\\..\\11-Piave_case\\inputs\\01-initial\\shp_network\\" #Path to the shp
name_river_network = "DCASCADE_Piave_tratti.shp"

#---------------------Folder to store the plots
figure_folder = path+'figures_all_reaches_sum\\'          # where you will store the figure

if not os.path.exists(figure_folder):
    os.makedirs(figure_folder)

#--------------------Output name you want to plot
output_name = 'Qbi_mob [m^3]'   # Output available in pickle file
# 'Qbi_mob [m^3]', 'Qbi_tr [m^3]'



##############################################################################

##### Usefull function for naming figures

def rename_names(output_name):
    '''For exemple, renames 'Volume out [m^3]' into 'Volume_out'
    to use for saving csv and plots
    '''
    new_name = ''
    for c in output_name:
        if c == ' ':
            new_name = new_name+'_'
        elif c == '[':
            break
        elif c== '-':
            break
        else:
            new_name = new_name+c
    new_name = new_name[:-1]
    return new_name

# Load network for reference 
ReachData = gpd.GeoDataFrame.from_file(path_river_network + name_river_network) #read shapefine from shp format
ReachData = ReachData.sort_values(by = 'FromN', ignore_index = True)
# ReachData_Piave = ReachData[ReachData['River'] == 'Po'] # select Po
Piave_idx = ReachData['FromN'].values
Piave_idx = Piave_idx.astype(int)
Piave_names=ReachData['Reach'].str[:4]



##### Make a stacked plot of the sum, x axis is the reach index

data_output_ext = pd.read_pickle(open( path + name_simu_ext + '.p' , "rb"))
my_data = data_output_ext[output_name]
n_reach = len(my_data[0][0, :, 0])
reach_FromN = np.arange(1, n_reach + 1, 1)
n_time = len(my_data)
times = np.arange(1, n_time + 1, 1)

# Reshape my data to remove the per grain size component
my_data_per_prov = np.zeros((n_time, n_reach, n_reach))
for t in range(n_time - 1):
    # Sum over provenances (axe 0)
    my_data_per_prov[t,:,:] = np.sum(my_data[t], axis = (2))

# Choose the colormap (viridis in this case)
cmap = cm.viridis

#create figure and graph axes
fig = plt.figure()
ax = plt.subplot(111)

# Sum all time steps
my_sum = np.nansum(my_data_per_prov, axis = 0)
n_reach = my_sum.shape[0]
reach_FromN = np.arange(1, n_reach + 1, 1)

# Colors and labels
colors = np.array([cmap(i / n_reach) for i in range(n_reach)])

ax.stackplot(reach_FromN, my_sum, linewidth = 2.5, labels = reach_FromN, colors = colors)

ax.legend(fontsize = 7, ncol = 3)#, bbox_to_anchor=(1, 1))

ax.set_xlabel('Reach index (FromN)', fontsize = 18)
ax.set_ylabel(output_name, fontsize = 16)
ax.tick_params(axis='y', which='major', labelsize=15)
ax.tick_params(axis='x', which='major', labelsize=12)

# Update the x-tick labels with the Piave names
ax.set_xticks(Piave_idx)
ax.set_xticklabels(Piave_names, fontsize=15, rotation = 45) 


fig.set_tight_layout(True)
fig.set_size_inches(2000./fig.dpi, 700./fig.dpi)
new_name = rename_names(output_name)
fig.savefig(figure_folder+str(new_name)+'_sum_per_provenance')







