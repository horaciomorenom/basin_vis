# Prompts

## Plotting Surface Feature

### Prompt 1

> I want to expand on the lorenz_jax.py file to be able to specify a specific "plotting surface" that is added to the config file as an expression of the form "x = f(y)" or any other explicit function of one variable in terms of the other. This is the implementation I have in mind:
>
> - create a new component in charge of the plotting coordinates to replace the current y=-x restriction. Ultimately, this component should produce the x,y,z coordinates for the grid of initial conditions to be plotted.
> - add a new config parameter that is a string for the function, and change the default parameter in the config.json file to be "y=-x"
> - the component should parse this string, and figure out the dependent (left) coordinate as well as the independent (right) expression and automatically apply the rule before the grid is initialized. You can assume the expression is algebraic, consisting of only relationships of +, -, *, /, ^, (, ). Build a tree from the expression and a function to evaluate it in the grid generation
> - add plotting surface to heading to the plots.

### Prompt 2

> move all this new code to a new file to separate the code

### Prompt 3

> change the config file to have ranges for all three variables, x,y,z and ignore the one that is dependent

## Rotation Video Feature

### Prompt 1

> I want to implement a feature to generate a video of different slices of space rotated about an axis. Here is my idea of the implementation:
>
> - create a new config file rotation_config similar to sweep_config where I specify an axis of rotation (e.g. z) and then ranges for one of the independent and axis variables (e.g. x, z) as well as number of frames.
> - similar to generate_video, make a python file generate_rotation that gets the parameters of the config file passed through terminal arguments. A bash script similar to generate_data parses the config file and creates instances of surfaces that span a rotation according to the specified parameters and produces data files similarly to generate_video
> - add plotting features to plotting.py as necessary. Instead of a horizontal axis, remove the ticks and add the radius (independent variable span / 2) and rotation angle for each frame.
> - make bash script to render the rotation video with similar parameters to render_video. Add a wallpaper flag to produce plots without axes.
> - add main .sh script to generate rotation data and render the rotation video. Add the wallpaper flag here also
