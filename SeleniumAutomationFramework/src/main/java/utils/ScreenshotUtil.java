package utils;

import org.openqa.selenium.*;
import org.apache.commons.io.FileUtils;
import java.io.File;
import java.io.IOException;
import config.ConfigReader;

public class ScreenshotUtil {
    public static String captureScreenshot(WebDriver driver, String testName) {
        String screenshotDir = ConfigReader.getProperty("screenshotPath");
        String filePath = screenshotDir + File.separator + testName + ".png";
        try {
            File src = ((TakesScreenshot) driver).getScreenshotAs(OutputType.FILE);
            FileUtils.copyFile(src, new File(filePath));
        } catch (IOException e) {
            e.printStackTrace();
        }
        return filePath;
    }
}
