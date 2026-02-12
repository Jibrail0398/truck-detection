import { createBrowserRouter } from "react-router";
import HomePage from "../pages/HomePage";
import ImagePage from "../pages/ImagePage";

const router = createBrowserRouter([
    {
        path:"/",
        element:<HomePage/>

    },
    {
        path:"/upload",
        element:<ImagePage/>
    }
]);

export default router;