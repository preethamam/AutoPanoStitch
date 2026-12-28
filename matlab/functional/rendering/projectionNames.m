function names = projectionNames()
    %PROJECTIONNAMES Names of all panorama projections.
    %
    % Syntax
    %   names = projectionNames()
    %
    % Outputs
    %   names - 1-by-P string array with the values that
    %           input.panorama.projection accepts, except "auto" and "all". They are also the
    %           fields of pictures (see displayPanorama) and the start of the file names.
    %
    % See also: panoramaCanvas, displayPanorama, savePanorama

    names = ["planar", "cylindrical", "spherical", "equirectangular", "stereographic", ...
        "mercator", "vedutismo", "fisheye", "orthographic", ...
        "transverseCylindrical", "transverseSpherical", "transverseMercator", "transverseVedutismo", ...
        "circularFisheye", "stereographicDown", "littlePlanet", "cubeFace", "fullSphere"];
end
