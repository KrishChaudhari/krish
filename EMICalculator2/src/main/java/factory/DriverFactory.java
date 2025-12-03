package factory;

import org.apache.log4j.Logger;
import org.openqa.selenium.WebDriver;
import org.openqa.selenium.chrome.ChromeOptions;
import org.openqa.selenium.edge.EdgeOptions;
import org.openqa.selenium.chrome.ChromeDriver;
import org.openqa.selenium.edge.EdgeDriver;

public class DriverFactory {
    private static final Logger log = Logger.getLogger(DriverFactory.class);
    private static WebDriver driver;

    // Initialize WebDriver based on browser name
    public static WebDriver initDriver(String browser) {
        try {
            if (browser.equalsIgnoreCase("chrome")) {
                ChromeOptions options = new ChromeOptions();
                options.setAcceptInsecureCerts(true);
                options.addArguments("--disable-notifications");

                log.info("Starting local Chrome");
                driver = new ChromeDriver(options);

            } else if (browser.equalsIgnoreCase("edge")) {
                EdgeOptions options = new EdgeOptions();
                options.setCapability("acceptInsecureCerts", true);

                log.info("Starting local Edge");
                driver = new EdgeDriver(options);

            } else {
                throw new IllegalArgumentException("Invalid browser: " + browser);
            }

            driver.manage().window().maximize();
            return driver;

        } catch (Exception e) {
            log.error("Driver initialization failed for browser: " + browser, e);
            return null;
        }
    }

    // Return the current WebDriver instance
    public static WebDriver getDriver() {
        return driver;
    }
}
